"""Build a model/target/context-bound candidate without adopting it online."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
from common.bridge import sha256_file
from quality_estimation.conditioned_review import conditioned_review_score, fit_conditioned_gate
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import SceneEnvironment, PHOTO_COLUMNS
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import validate_model_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.tolerant_review import tolerant_review_definition, tolerant_targets
from quality_estimation.review_target_registry import target_definition,targets_for_pack,normal_mask


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','comparison','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--candidate',required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('never overwrite a frozen review bundle')
    report=read(a.comparison/'summary.json');spec=read(a.inputs)
    if report['inputs_sha256']!=sha256_file(a.inputs):raise ValueError('comparison inputs changed')
    policy_path=a.comparison/'policies.json'
    if report['policies_sha256']!=sha256_file(policy_path):raise ValueError('Dev policies changed')
    chosen=read(policy_path)[a.candidate]
    if not chosen['publishable']:raise ValueError('this policy is not a deployable candidate')
    reference=SupportAwareReview(spec['reference_bundle'])
    model_record=report['models'][chosen['error_model']]
    error_path=Path(model_record['model'])
    if sha256_file(error_path)!=model_record['model_sha256']:raise ValueError('chosen error GP changed')
    error=SpatialQualityGP.load(error_path);validate_model_perception(error,reference.spec)
    record=model_record['target_record']
    reused=record is None
    if reused:
        definition=reference.spec['review_target_definition']
        record=dict(reference.spec.get('error_model_record',{}),definition=definition,
            target_definition_sha256=reference.spec['review_target_definition_sha256'],
            existing_error_GP_reused=True,GP_target_not_relabelled=True)
    else:definition=record['definition']
    if record['target_definition_sha256']!=visibility_definition_sha256(definition):
        raise ValueError('chosen GP target definition differs')
    context=report['contexts'][chosen['environment']];environment=SceneEnvironment(context['bundle'])
    if sha256_file(environment.root/'environment_manifest.json')!=context['manifest_sha256']:
        raise ValueError('chosen RGB context changed')
    root=a.output;root.mkdir(parents=True)
    for source,destination in [(reference.root/'quality_model.npz',root/'quality_model.npz'),
                               (error_path,root/'error_model.npz')]:
        shutil.copyfile(source,destination)
        if sha256_file(source)!=sha256_file(destination):raise ValueError('model copy differs')
    for source in environment.root.rglob('*'):
        if source.is_file():
            destination=root/'environment'/source.relative_to(environment.root)
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
            if sha256_file(source)!=sha256_file(destination):raise ValueError('environment copy differs')
    hashes={name:sha256_file(root/name)for name in ['quality_model.npz','error_model.npz']}
    calibration=dict(reference.calibration,model_sha256=hashes,
        quality_calibration_reused=True,
        original_quality_calibration_sha256=sha256_file(reference.root/'calibration.json'),
        quality_calibration_scope='Unchanged whole-IoU GP retains its previous quality residual calibration; the new review-normal Cal gate is separate.')
    save(root/'calibration.json',calibration)
    normal_recipe=spec.get('target_recipe','stats_r1')
    normal_definition=target_definition(normal_recipe,'binary_events')
    gate=dict(chosen['gate'],perception_identity=reference.identity,
        error_model_sha256=hashes['error_model.npz'],
        environment_manifest_sha256=context['manifest_sha256'],
        target_definition_sha256=record['target_definition_sha256'],
        calibration_normal_target_definition=normal_definition,
        calibration_normal_target_definition_sha256=visibility_definition_sha256(normal_definition),
        calibration_pack_sha256=sha256_file(Path(spec['datasets']['calibration']['pack'])),
        calibration_target_pack_sha256=sha256_file(Path(spec['datasets']['calibration']['dense'])),
        comparison_summary_sha256=sha256_file(a.comparison/'summary.json'),
        normal_recipe=normal_recipe,
        normal_definition='No supported near FN/FP or offroad FP under the explicit target recipe; unknown FN support excluded; far-only weakness is diagnostic, not physical visibility/safety truth',
        source_sha256=sha256_file(Path(__file__)))
    save(root/'review_conditioning.json',gate)
    policy=dict(reference.policy,model_sha256=hashes,utility_weights=gate['utility_weights'],
        mode='supported_utility',grouping='global',beta=0.,information_fraction=0.,
        adopted=False,purpose='frozen_confirmation_candidate',
        contextual_score_units='max(weighted GP mean / RGB-context cutoff, optional common-near GP mean / cutoff); not an IoU or probability',
        review_conditioning_sha256=sha256_file(root/'review_conditioning.json'))
    policy.pop('source_settings_sha256',None)
    save(root/'policy.json',policy)
    env_selection={k:environment.spec.get(k)for k in ['representation','method','k','seed','ood_classifier_checks','representation_scope','semantic_mapping_scope']}
    manifest=dict(version=reference.spec['version']if reused else'support-aware-review-bundle-2',purpose='frozen_confirmation_candidate',
        perception_identity=reference.identity,checkpoint_sha256=reference.identity['checkpoint_sha256'],
        perception_weights=reference.spec['perception_weights'],profile=reference.profile.version,
        regions_sha256=reference.profile.regions_sha256,
        review_target_definition=definition,review_target_definition_sha256=record['target_definition_sha256'],
        training_rgb_input_transform=reference.spec['training_rgb_input_transform'],
        runtime_rgb_transform=reference.spec['runtime_rgb_transform'],
        quality_kind='GP',error_kind='GP',quality_columns=reference.quality_columns,
        error_columns=error.feature_names_.tolist(),
        ordered_features=list(dict.fromkeys(reference.quality_columns+error.feature_names_.tolist())),
        quality_model_record=reference.spec.get('quality_model_record'),
        error_model_record=record,environment_selection=env_selection,
        review_conditioning_file='review_conditioning.json',
        source_sha256=sha256_file(Path(__file__)),comparison_summary_sha256=sha256_file(a.comparison/'summary.json'),
        artifact_sha256={str(f.relative_to(root)):sha256_file(f)for f in root.rglob('*')if f.is_file()},
        automatic_admission=False,live_connection_completed=False)
    save(root/'bundle_manifest.json',manifest)
    candidate=SupportAwareReview(root,perception_identity=reference.identity)
    schema=read(spec['schema'])
    for role in ['development','calibration']:
        pack_path=Path(spec['datasets'][role]['pack']);pack_receipt=read(pack_path.with_suffix('.json'))
        if pack_receipt['sha256']!=sha256_file(pack_path):raise ValueError('verification pack changed')
        if role=='calibration'and pack_receipt.get('role')!='calibration_only':
            raise ValueError('review gates require a separately declared Cal population')
        with np.load(spec['datasets'][role]['pack'])as z:data={k:z[k]for k in z.files}
        with np.load(spec['datasets'][role]['environment'])as z:h=z['X']
        vectors=feature_matrix(data,schema,candidate.columns)
        env_vectors=np.c_[h,data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
        prediction=candidate.predict(vectors,env_vectors)
        errors=error.predict(feature_matrix(data,schema,candidate.error_columns),observation=False)[0]
        if role=='calibration':
            with np.load(spec['datasets'][role]['dense'])as z:
                if not np.array_equal(data['ids'],z['ids']):raise ValueError('Cal target membership changed')
                normal=normal_mask(targets_for_pack(z,normal_recipe))
            settings=chosen['gate']
            recalculated=fit_conditioned_gate(errors@candidate.weights,errors[:,0],normal,
                environment.predict(env_vectors),data['site'],**{k:settings[k]for k in[
                    'grouping','minimum_normal','minimum_roads','shrinkage','near_override']},
                maximum_normal_rate=settings['maximum_cal_normal_rate'])
            if any(settings[k]!=v for k,v in recalculated.items()):
                raise ValueError('chosen context gate does not reproduce on its separate Cal targets')
        expected=conditioned_review_score(errors@candidate.weights,errors[:,0],environment.predict(env_vectors),chosen['gate'])
        np.testing.assert_allclose(prediction['review_score'],expected['normalized_review_score'],rtol=0,atol=1e-9)
        for start in range(0,min(len(data['ids']),32),8):
            small=candidate.predict(vectors[start:start+8],env_vectors[start:start+8])
            np.testing.assert_allclose(small['review_score'],prediction['review_score'][start:start+8],rtol=0,atol=1e-9)
        if not np.array_equal(candidate.model.predict(feature_matrix(data,schema,candidate.quality_columns))[0],
                              reference.model.predict(feature_matrix(data,schema,reference.quality_columns))[0]):
            raise ValueError('whole-IoU GP changed')
    (root/'_SUCCESS').write_text(sha256_file(root/'bundle_manifest.json')+'\n')
    print('VERIFIED TARGET/CONTEXT BUNDLE; NOT ADOPTED',a.candidate,flush=True)


if __name__=='__main__':main()

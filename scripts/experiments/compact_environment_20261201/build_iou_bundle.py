"""Bind one Cal-fitted compact policy to exact GP/NN/environment artifacts."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,shutil
import numpy as np
from common.bridge import sha256_file
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_target_registry import target_definition,targets_for_pack,normal_mask,validate_definition
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import validate_model_perception,validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.event_recording import ReviewTrigger


def read(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['comparison','candidate','output']:
        p.add_argument('--'+name,type=Path if name!='candidate'else str,required=True)
    p.add_argument('--shared-environment',type=Path,help='Use the primary frozen appearance model for a constant global comparator only')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve version-bound bundles')
    report=read(a.comparison/'summary.json');policies=read(a.comparison/'policies.json')
    if report['policies_sha256']!=sha256_file(a.comparison/'policies.json'):raise ValueError('Cal policy table changed')
    chosen=policies[a.candidate]
    # The exact input file is archived alongside a comparison, not recovered
    # by guessing a currently edited configuration or model pointer.
    inputs=read(a.comparison/'inputs.json')
    if sha256_file(a.comparison/'inputs.json')!=report['inputs_sha256']:raise ValueError('comparison inputs changed')
    reference=SupportAwareReview(inputs['reference_bundle'])
    env_spec=report['contexts'][chosen['environment']];env=CompactSceneEnvironment(env_spec['root'])
    if sha256_file(env.root/'environment_manifest.json')!=env_spec['manifest_sha256']:
        raise ValueError('compact context changed after comparison')
    if a.shared_environment:
        if chosen['gate']['grouping']!='global'or chosen['gate']['kind']!='group_reference'or chosen['gate']['groups']:
            raise ValueError('only a constant global reference can reuse primary appearance metadata')
        env=CompactSceneEnvironment(a.shared_environment)
    paths={key:Path(inputs.get(key,reference.root/(key+'.npz')))for key in ['quality_model','error_model']}
    for key,path in paths.items():
        if sha256_file(path)!=report[key+'_sha256']:raise ValueError('selected GP artifact changed')
        gp=SpatialQualityGP.load(path);validate_model_perception(gp,reference.spec)
    entry=inputs['datasets']['calibration'];pack=Path(entry['pack']);tr=Path(entry['target'])
    receipt=read(pack.with_suffix('.json'));validate_pack_perception(receipt,reference.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(pack)or receipt['index_sha256']!=sha256_file(Path(entry['index'])):
        raise ValueError('Cal source or role index changed')
    rows=read(entry['index'])[entry['index_key']]['rows']
    if any(r.get('adaptation_role')!='calibration'for r in rows):raise ValueError('separate Cal roles required')
    with np.load(pack,allow_pickle=False)as z:d={k:z[k]for k in z.files}
    with np.load(tr,allow_pickle=False)as z:t={k:z[k]for k in z.files}
    if read(tr.with_suffix('.json'))['sha256']!=sha256_file(tr):raise ValueError('Cal targets changed')
    if any(not np.array_equal(d[k],t[k])for k in ['ids','input_pixel_sha256','counts']):
        raise ValueError('Cal GT membership, encoded pixels or counts differ')
    schema=read(entry['schema']);definition=target_definition(inputs['target_recipe'])
    qmodel=SpatialQualityGP.load(paths['quality_model']);quality,cov=qmodel.predict(feature_matrix(d,schema,reference.quality_columns))
    q=quality[:,0].clip(0,1);sd=np.sqrt(np.maximum(cov[:,0,0],1e-6));valid=np.isfinite(d['y'])
    residual=np.sort((d['y'][valid]-q[valid])/sd[valid])
    if len(residual)<100:raise ValueError('Cal quality interval support insufficient')
    a.output.mkdir(parents=True);root=a.output
    for key,path in paths.items():shutil.copyfile(path,root/(key+'.npz'))
    (root/'environment').mkdir()
    for source in env.root.iterdir():
        if not source.is_file():raise ValueError('compact environment has an unexpected subdirectory')
        shutil.copyfile(source,root/'environment'/source.name)
    # A public runtime retains just the two versioned environment artifacts.
    if set(p.name for p in(root/'environment').iterdir())!={'environment_manifest.json','compact_state.npz'}:
        raise ValueError('unexpected environment files in frozen runtime')
    hashes={key+'.npz':sha256_file(root/(key+'.npz'))for key in paths}
    save(root/'calibration.json',dict(perception_identity=reference.identity,model_sha256=hashes,
        signed_quality_residuals=residual.tolist(),interval_residual_bounds=np.quantile(residual,[.05,.95]).tolist(),
        calibration_pack_sha256=sha256_file(pack),calibration_role_index_sha256=sha256_file(Path(entry['index'])),
        scope='Empirical standardized whole-IoU residuals on separate Cal; no conditional or safety coverage guarantee'))
    gate=dict(chosen['gate'],perception_identity=reference.identity,model_sha256=hashes,
        utility_weights=reference.weights.tolist(),environment_manifest_sha256=sha256_file(root/'environment/environment_manifest.json'),
        calibration_pack_sha256=sha256_file(pack),calibration_target_pack_sha256=sha256_file(tr),
        calibration_normal_target_definition=definition,calibration_normal_target_definition_sha256=visibility_definition_sha256(definition),
        comparison_summary_sha256=sha256_file(a.comparison/'summary.json'),source_sha256=sha256_file(Path(__file__)))
    save(root/'conditional_iou.json',gate)
    policy=dict(reference.policy,mode='conditional_iou',grouping=gate['grouping'],model_sha256=hashes,
        beta=0.,information_fraction=0.,information_mode='pointwise',balanced_floor=0.,
        adopted=False,purpose='frozen_compact_IoU_confirmation_candidate',
        conditional_IoU_sha256=sha256_file(root/'conditional_iou.json'),
        score_units='1 + maximum of conditional estimated-IoU deficit and GP-utility guard margin, each scaled by0.1. Not a probability.')
    policy.pop('source_settings_sha256',None);save(root/'policy.json',policy)
    if gate.get('guard_kind')=='separate_near_offroad':
        policy['score_units']='1 + maximum of conditional estimated-IoU deficit, near GP task excess and offroad GP task excess, scaled by0.1. Far-only output is diagnostic. Not a probability.'
        save(root/'policy.json',policy)
    if gate.get('require_GP_corroboration'):
        policy['score_units']='1 + max(min(conditional estimated-IoU deficit, moderate near/offroad GP excess), severe GP-head excess), scaled by0.1. Far-only output is diagnostic; not a probability.'
        save(root/'policy.json',policy)
    if gate.get('guard_kind')=='none':
        policy['score_units']='1 + conditional estimated-IoU deficit scaled by0.1 on supported frames. GP error means are diagnostic, not a trigger. Not a probability.'
        save(root/'policy.json',policy)
    error_definition=inputs.get('error_target_definition',reference.spec['review_target_definition'])
    if 'error_target_definition'in inputs:validate_definition(error_definition)
    version='support-aware-review-bundle-2'if 'error_target_definition'in inputs else reference.spec['version']
    manifest=dict(version=version,perception_identity=reference.identity,checkpoint_sha256=reference.identity['checkpoint_sha256'],
        perception_weights='model_state_dict',profile=reference.profile.version,regions_sha256=reference.profile.regions_sha256,
        quality_kind='GP',error_kind='GP',quality_columns=reference.quality_columns,error_columns=reference.error_columns,
        ordered_features=reference.columns,review_target_definition=error_definition,
        review_target_definition_sha256=visibility_definition_sha256(error_definition),
        conditional_iou_file='conditional_iou.json',training_rgb_input_transform=reference.spec['training_rgb_input_transform'],
        runtime_rgb_transform=reference.spec['runtime_rgb_transform'],source_sha256=sha256_file(Path(__file__)),
        reference_bundle_sha256=sha256_file(reference.root/'bundle_manifest.json'),
        comparison_summary_sha256=sha256_file(a.comparison/'summary.json'),
        artifact_sha256={str(path.relative_to(root)):sha256_file(path)for path in root.rglob('*')if path.is_file()},
        purpose='Frozen conditional-IoU experiment; promotion is a separate holdout decision',
        primary_appearance_reused_for_constant_common_reference=bool(a.shared_environment),automatic_training_admission=False)
    save(root/'bundle_manifest.json',manifest)
    candidate=SupportAwareReview(root,perception_identity=reference.identity)
    pred=candidate.predict(feature_matrix(d,schema,candidate.columns),feature_matrix(d,schema,candidate.environment.columns))
    normal=normal_mask(targets_for_pack(t,inputs['target_recipe']));critical=targets_for_pack(t,inputs['target_recipe'])['error_targets'][:,[0,2]].any(1)
    old=read(inputs['recording_policy'])
    recording={key:old[key]for key in ['version','consecutive_frames','cooldown_seconds','maximum_prediction_gap_seconds',
        'exit_consecutive_frames','continuous_failure_recording','recording_semantics']}
    recording.update(created_utc=datetime.now(timezone.utc).isoformat(),entry_score=1.,exit_score=.9,
        perception_checkpoint_sha256=reference.identity['checkpoint_sha256'],bundle_manifest_sha256=sha256_file(root/'bundle_manifest.json'),
        review_policy_sha256=sha256_file(root/'policy.json'),conditional_IoU_sha256=sha256_file(root/'conditional_iou.json'),
        environment_manifest_sha256=sha256_file(root/'environment/environment_manifest.json'),
        uses_online_ground_truth=False,automatic_training_admission=False,
        priority_definition=policy['score_units'],score_definition='Normalized margin; empirical reference, not a failure probability',
        calibration=dict(rows=len(q),normal_rows=int(normal.sum()),critical_rows=int(critical.sum()),
            normal_frame_trigger_rate=float((pred['review_score'][normal]>=1).mean()),
            error_frame_trigger_rate=float((pred['review_score'][critical]>=1).mean())if critical.any()else None,
            scope='Cal pointwise rates only. Continuous clips, temporal hysteresis and unseen environments require separate confirmation.'))
    save(root.parent/'recording_policy.json',recording)
    # An optional GT-information request must be recalibrated when its quality
    # GP changes. It never reuses a different version's uncertainty threshold.
    _,latent=qmodel.predict(feature_matrix(d,schema,reference.quality_columns),observation=False)
    noise=float(qmodel.noise_variance*qmodel.y_scale_[0]**2)
    information=.5*np.log1p(np.maximum(latent[:,0,0],0)/noise)
    save(root.parent/'exploration_policy.json',dict(
        version='GP-label-acquisition-policy-1',created_utc=datetime.now(timezone.utc).isoformat(),
        enabled=True,perception_checkpoint_sha256=reference.identity['checkpoint_sha256'],
        bundle_manifest_sha256=sha256_file(root/'bundle_manifest.json'),
        quality_model_sha256=hashes['quality_model.npz'],
        calibration_pack_sha256=sha256_file(pack),schema_sha256=sha256_file(Path(entry['schema'])),
        source_sha256=sha256_file(Path(__file__)),uses_online_ground_truth=False,automatic_training_admission=False,
        information_gain_threshold_nats=float(np.quantile(information,.95)),calibration_rows=len(information),
        cooldown_seconds=60.,quota_period_seconds=600.,maximum_requests_per_period=4,consecutive_frames=2,
        pending_anchor_limit=16,declares_perception_failure=False,GT_labels_observed_online=False,
        criterion='0.5*log(1+conditional latent whole-IoU variance/assumed fitted GP residual-noise variance)',
        scope='Separate optional GT-information quota; default recording remains OFF. Cal95th-percentile pointwise information is a heuristic, not evidence of label efficiency or physical failure.'))
    ReviewTrigger(recording,dict(perception_checkpoint_sha256=reference.identity['checkpoint_sha256'],bundle_manifest_sha256=recording['bundle_manifest_sha256']))
    candidate.verify_unchanged()
    save(root.parent/'build_receipt.json',dict(bundle_manifest_sha256=sha256_file(root/'bundle_manifest.json'),
        recording_policy_sha256=sha256_file(root.parent/'recording_policy.json'),
        exploration_policy_sha256=sha256_file(root.parent/'exploration_policy.json'),Cal_prediction_finite=True,
        source_columns=len(set(candidate.columns+candidate.environment.columns)),environment_columns=len(env.columns),
        quality_columns=len(candidate.quality_columns),review_columns=len(candidate.error_columns),
        source_sha256=sha256_file(Path(__file__)),deployed=False))
    print('COMPACT BUNDLE VERIFIED; NOT DEPLOYED',sha256_file(root/'bundle_manifest.json'),flush=True)


if __name__=='__main__':main()

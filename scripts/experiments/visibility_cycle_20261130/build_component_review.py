"""Package a development-selected component policy for offline confirmation."""
from pathlib import Path
import argparse,json,shutil
from common.bridge import sha256_file
from quality_estimation.component_review import ComponentReview
from quality_estimation.coherent_visibility import definition
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.support_aware_review import SupportAwareReview


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['grid','FN-record','FP-model','environment','reference-bundle','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--candidate-index',type=int,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('never overwrite a component review candidate')
    grid=read(a.grid);chosen=grid['results'][a.candidate_index]
    if chosen['target_recipe']!='coherent_contrast02_band16_r1':
        raise ValueError('component candidate requires the explicit coherent16 review target')
    records=read(a.FN_record)['models'];record=next(r for r in records if r['name']==chosen['FN_model'])
    fn=Path(record['model'])
    if record['model_sha256']!=sha256_file(fn):raise ValueError('FN model changed')
    if grid['component_model_sha256']!=sha256_file(a.FP_model):raise ValueError('component FP model changed')
    reference=SupportAwareReview(a.reference_bundle)
    root=a.output;root.mkdir(parents=True)
    for source,name in [(reference.root/'quality_model.npz','quality_model.npz'),
                        (fn,'FN_model.npz'),(a.FP_model,'component_FP_model.npz')]:
        shutil.copyfile(source,root/name)
        if sha256_file(source)!=sha256_file(root/name):raise ValueError('component model copy differs')
    # Portable experiment volumes may reject POSIX timestamp/mode writes.
    # Copy bytes only; artifact hashes below validate the resulting contents.
    for source in a.environment.rglob('*'):
        if source.is_file():
            destination=root/'environment'/source.relative_to(a.environment)
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
            if sha256_file(source)!=sha256_file(destination):raise ValueError('environment copy differs')
    policy=dict(version='offline-component-review-policy-1',candidate_use='offline_only',
        FN_utility_weights=[1.,0.,.5],FP_LCB_beta=chosen['FP_LCB_beta'],FP_severity_floor=.2,
        gates=chosen['gates'],grouping=chosen['grouping'],normal_reference_population=chosen['population'],
        score='max(FN-normalized GP utility, normalized area-weighted component FP latent lower value)',
        score_is_probability=False,online_trigger_validated=False,automatic_training_admission=False)
    save(root/'policy.json',policy)
    from quality_estimation.spatial_gp import SpatialQualityGP
    columns=SpatialQualityGP.load(fn).feature_names_.tolist()
    manifest=dict(version='offline-component-review-bundle-1',candidate_use='offline_only',
        perception_identity=reference.identity,checkpoint_sha256=reference.identity['checkpoint_sha256'],
        perception_weights=reference.spec['perception_weights'],
        profile=reference.profile.version,regions_sha256=reference.profile.regions_sha256,
        review_target_definition=definition(16),review_target_definition_sha256=visibility_definition_sha256(definition(16)),
        quality_columns=reference.quality_columns,FN_columns=columns,
        ordered_features=list(dict.fromkeys(reference.quality_columns+columns)),
        source_grid_sha256=sha256_file(a.grid),source_grid_candidate_index=a.candidate_index,
        source_FN_record_sha256=sha256_file(a.FN_record),source_sha256=sha256_file(Path(__file__)),
        artifact_sha256={str(f.relative_to(root)):sha256_file(f)for f in root.rglob('*')if f.is_file()},
        same_whole_IoU_model=True,online_connection_completed=False,
        scope='GT-free offline ranking. No validation of a live recording trigger or physical visibility truth.')
    save(root/'bundle_manifest.json',manifest);ComponentReview(root,perception_identity=reference.identity)
    (root/'_SUCCESS').write_text(sha256_file(root/'bundle_manifest.json')+'\n')
    print('COMPONENT REVIEW BUNDLE VERIFIED; OFFLINE ONLY',a.candidate_index,flush=True)


if __name__=='__main__':main()

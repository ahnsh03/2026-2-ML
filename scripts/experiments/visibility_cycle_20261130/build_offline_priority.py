"""Package fixed GP scores and a development-selected offline ranking rule."""
from pathlib import Path
import argparse,json,shutil
from common.bridge import sha256_file
from quality_estimation.offline_priority import OfflineReviewPriority
from quality_estimation.support_aware_review import SupportAwareReview


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    for name in ['base-bundle','base-policy','component-model','gate-bundle','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--FP-weight',type=float,choices=[.2,.35,.5,.75,1.],default=.75)
    a=p.parse_args();repo=a.repo.resolve()
    if a.output.exists():raise ValueError('preserve offline priority releases')
    base=(repo/a.base_bundle).resolve();base.relative_to(repo)
    event=(repo/a.base_policy).resolve();event.relative_to(repo)
    model=SupportAwareReview(base);reference=json.loads(event.read_text())
    if reference['bundle_manifest_sha256']!=sha256_file(base/'bundle_manifest.json'):
        raise ValueError('legacy baseline recording policy differs')
    gate=json.loads((a.gate_bundle/'policy.json').read_text())
    root=a.output;root.mkdir(parents=True)
    shutil.copyfile(a.component_model,root/'component_FP_model.npz')
    if sha256_file(a.component_model)!=sha256_file(root/'component_FP_model.npz'):
        raise ValueError('component weight copy differs')
    for source in(a.gate_bundle/'environment').rglob('*'):
        if source.is_file():
            destination=root/'environment'/source.relative_to(a.gate_bundle/'environment')
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
            if sha256_file(source)!=sha256_file(destination):raise ValueError('environment copy differs')
    policy=dict(version='offline-review-priority-policy-1',candidate_use='offline_only',
        mode='legacy_FP_max',FP_weight=a.FP_weight,base_entry_score=reference['entry_score'],
        component_LCB_beta=0.,component_gate=gate['gates']['FP'],
        score_is_probability=False,online_trigger_validated=False,
        source_gate_bundle_sha256=sha256_file(a.gate_bundle/'bundle_manifest.json'),
        scope='max(pinned legacy/op2 normalized score,FP_weight*component FP ratio); fixed-budget ranking only')
    (root/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    manifest=dict(version='offline-review-priority-bundle-1',candidate_use='offline_only',
        perception_identity=model.identity,profile=model.profile.version,regions_sha256=model.profile.regions_sha256,
        base_bundle_repository_path=str(base.relative_to(repo)),
        base_bundle_manifest_sha256=sha256_file(base/'bundle_manifest.json'),
        base_event_policy_repository_path=str(event.relative_to(repo)),base_event_policy_sha256=sha256_file(event),
        summary_columns=model.columns,per_component_features=26,
        evaluation_target_recipe='coherent_contrast02_band16_r1',
        source_legacy_target_definition_sha256=model.spec['review_target_definition_sha256'],
        source_component_model_sha256=sha256_file(a.component_model),
        automatic_training_admission=False,online_adoption_eligible=False,
        source_sha256=sha256_file(Path(__file__)),
        artifact_sha256={str(f.relative_to(root)):sha256_file(f)for f in root.rglob('*')if f.is_file()})
    (root/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    OfflineReviewPriority(root,repo)
    (root/'_SUCCESS').write_text(sha256_file(root/'bundle_manifest.json')+'\n')
    print('OFFLINE PRIORITY VERIFIED; NOT AN ONLINE RECORDING POLICY',flush=True)


if __name__=='__main__':main()

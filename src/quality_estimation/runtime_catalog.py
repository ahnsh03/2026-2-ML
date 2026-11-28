"""Verify pinned manifests for repository-managed runtime bundles."""
from pathlib import Path
import json
from common.bridge import sha256_file


def registered_runtimes(catalog):
    bundles={'primary':dict(path=catalog['reference_review_bundle'],bundle_manifest_sha256=catalog['review_bundle_manifest_sha256'])}
    for name,spec in catalog.get('comparison_review_bundles',{}).items():
        bundles[{'GP_only':'GP','RF_only':'RF'}.get(name,name)]=spec
    current=dict(perception_release=catalog.get('perception_release'),review_bundles=bundles)
    return [current]+catalog.get('historical_runtimes',[])


def verify_repository_bundle(path,repo_root=None):
    root=Path(repo_root)if repo_root is not None else Path(__file__).resolve().parents[2]
    path=Path(path).resolve()
    try:relative=str(path.relative_to(root.resolve()))
    except ValueError:return  # Explicit external research inputs retain their own bundle checks.
    if not relative.startswith('models/'):return
    catalog=json.loads((root/'models/catalog.json').read_text());pins={}
    for runtime in registered_runtimes(catalog):
        for spec in runtime['review_bundles'].values():pins[spec['path']]=spec['bundle_manifest_sha256']
    if relative not in pins or sha256_file(path/'bundle_manifest.json')!=pins[relative]:raise ValueError('repository runtime bundle is not the pinned catalog release')


def online_runtime(manifest, repo_root=None):
    """Resolve one model-bound recording runtime before starting any process."""
    root=(Path(repo_root)if repo_root is not None else Path(__file__).resolve().parents[2]).resolve()
    spec=json.loads(Path(manifest).read_text())
    if spec.get('version')!='online-review-runtime-1':raise ValueError('unknown online runtime')
    paths={}
    for key in ['perception_release','review_root','event_policy']:
        path=(root/spec[key]).resolve();path.relative_to(root)
        if not path.exists():raise ValueError('online artifact missing: '+key)
        paths[key]=path
    event=json.loads(paths['event_policy'].read_text())
    if event.get('test_only'):raise ValueError('controlled fixture policy cannot be an online release')
    from .perception_identity import resolve_public_perception
    _,identity,_=resolve_public_perception(paths['perception_release'],root/'config/perception_releases.json')
    bundle=paths['review_root']/'primary'
    verify_repository_bundle(bundle,root)
    digest=sha256_file(bundle/'bundle_manifest.json')
    bundle_spec=json.loads((bundle/'bundle_manifest.json').read_text())
    if (spec['perception_identity']!=identity or bundle_spec['perception_identity']!=identity
        or spec['bundle_manifest_sha256']!=digest
        or spec['recording_policy_sha256']!=sha256_file(paths['event_policy'])
        or event['bundle_manifest_sha256']!=digest
        or event['perception_checkpoint_sha256']!=identity['checkpoint_sha256']
        or event['review_policy_sha256']!=sha256_file(bundle/'policy.json')
        or event.get('uses_online_ground_truth')is not False
        or event.get('automatic_training_admission')is not False):
        raise ValueError('online manifest/model/recording identity differs')
    return spec,paths


def resolve_replay_runtime(context,repo_root=None):
    """Replay the recorded version/families, even after a new default is adopted."""
    root=Path(repo_root)if repo_root is not None else Path(__file__).resolve().parents[2]
    catalog=json.loads((root/'models/catalog.json').read_text())
    wanted=context['bundle_manifest_sha256']
    if not isinstance(wanted,dict)or 'primary'not in wanted:raise ValueError('unsupported recorded review families')
    if set(wanted)not in [{'primary'},{'primary','GP','RF'}]:raise ValueError('recorded family combination is not supported by the replay CLI')
    for runtime in registered_runtimes(catalog):
        bundles=runtime['review_bundles']
        if any(name not in bundles or bundles[name]['bundle_manifest_sha256']!=digest for name,digest in wanted.items()):continue
        release=(root/runtime['perception_release']).resolve();release.relative_to(root.resolve())
        identity=json.loads((release/'release.json').read_text())['perception_identity']
        if identity!=context['perception_identity']:continue
        primary=Path(bundles['primary']['path'])
        if any(Path(bundles[name]['path']).parent!=primary.parent for name in wanted):
            raise ValueError('recorded model families use different release roots')
        return dict(perception_release=runtime['perception_release'],review_root=str(primary.parent),
                    primary_only=set(wanted)=={'primary'})
    raise ValueError('recorded perception/review pair is not pinned in the current or historical runtime catalog')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--context',type=Path,required=True);a=p.parse_args()
    result=resolve_replay_runtime(json.loads(a.context.read_text()))
    print(result['perception_release']);print(result['review_root']);print(str(result['primary_only']).lower())

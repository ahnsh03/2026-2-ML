"""Publish only the accepted, identity-matched inference artifacts.

The offline decision is immutable. Publication cannot promote a diagnostic
control, rewrite a frozen bundle, or silently replace a historical runtime.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import shutil

from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation
from quality_estimation.support_aware_review import SupportAwareReview
try:
    from .report import validate as validate_reports
    from .decide_adoption import choose
except ImportError:
    from report import validate as validate_reports
    from decide_adoption import choose


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def checked_path(root, relative):
    path = (root/relative).resolve()
    path.relative_to(root.resolve())
    return path


def verify_recording(policy_path, bundle):
    policy = read(policy_path)
    model = SupportAwareReview(bundle)
    if (policy.get('test_only') or policy.get('uses_online_ground_truth') is not False
            or policy.get('automatic_training_admission') is not False
            or policy['perception_checkpoint_sha256'] != model.identity['checkpoint_sha256']
            or policy['bundle_manifest_sha256'] != sha256_file(bundle/'bundle_manifest.json')
            or policy['review_policy_sha256'] != sha256_file(bundle/'policy.json')):
        raise ValueError('recording calibration is not bound to the accepted runtime')
    return policy


def copy_bundle(source, destination, identity):
    model = SupportAwareReview(source, perception_identity=identity)
    if (source/'_SUCCESS').read_text().strip()!=sha256_file(source/'bundle_manifest.json'):
        raise ValueError('source review bundle is not complete')
    if destination.exists():
        raise ValueError('preserve an existing runtime release')
    # Copy the verified inference inventory only, without fit arrays or ledgers.
    relative = ['bundle_manifest.json', '_SUCCESS', *model.spec['artifact_sha256']]
    for name in relative:
        path = checked_path(source, name)
        target = checked_path(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if sha256_file(path) != sha256_file(target):
            raise ValueError('published bytes differ')
    SupportAwareReview(destination, perception_identity=identity).verify_unchanged()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['repo', 'freeze', 'neural', 'review', 'decision', 'selected-ready', 'parent-ready']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--runtime-version', required=True)
    parser.add_argument('--perception-version', default='m-v6-r3-20261129')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    freeze, neural, review, decision = validate_reports(args.freeze,args.neural,args.review,args.decision)
    if args.output.exists():
        raise ValueError('preserve a previous publication receipt')
    if decision['source_freeze_sha256'] != sha256_file(args.freeze):
        raise ValueError('adoption decision belongs to a different freeze')
    recomputed=choose(freeze,neural,review)
    if any(decision.get(key)!=value for key,value in recomputed.items()):
        raise ValueError('publication decision differs from the assessment gates')
    if not decision['new_online_pipeline_accepted']:
        raise ValueError('no new accepted runtime: retain the previous release explicitly')
    name = decision['online_review_name']
    if name not in [freeze['primary_review_name'], freeze['parent_review_name']]:
        raise ValueError('diagnostic controls cannot be published as the primary')
    ready_path = args.selected_ready if name == freeze['primary_review_name'] else args.parent_ready
    ready = read(ready_path)
    pinned_ready = freeze['models_ready_sha256'] if name == freeze['primary_review_name'] else freeze['parent_models_ready_sha256']
    if sha256_file(ready_path) != pinned_ready:
        raise ValueError('prepared release changed after confirmation freeze')
    identity = identity_from_adaptation(ready['perception_run'])
    if identity != decision['online_perception_identity'] or identity != ready['perception_identity']:
        raise ValueError('perception/review version mismatch')
    bundle = Path(ready['bundles']['primary'])
    if (str(bundle) != decision['online_bundle']
            or sha256_file(bundle/'bundle_manifest.json') != decision['online_bundle_manifest_sha256']):
        raise ValueError('accepted primary differs')
    event_source = Path(ready['recording_policy'])
    if sha256_file(event_source) != decision['recording_policy']['sha256']:
        raise ValueError('recording policy changed after freeze')
    verify_recording(event_source, bundle)
    registry_path = root/'config/perception_releases.json'
    registry = read(registry_path)
    matches = [(version, entry) for version, entry in registry['releases'].items()
               if entry.get('checkpoint_sha256') == identity['checkpoint_sha256']
               and entry.get('adaptation_run_sha256') == identity['adaptation_run_sha256']]
    if matches:
        version, entry = matches[0]
        release_relative = entry['repository_model_release']
        if sha256_file(root/release_relative/'release.json') != entry['repository_release_manifest_sha256']:
            raise ValueError('registered perception release changed')
    else:
        version = args.perception_version
        if not decision['neural_development_promotion'] or version in registry['releases']:
            raise ValueError('a new perception release requires its own accepted neural update')
        release_relative = 'models/perception/'+version
        directory = root/release_relative
        if directory.exists():
            raise ValueError('preserve an existing perception release')
        directory.mkdir(parents=True)
        shutil.copyfile(Path(ready['perception_run'])/'checkpoint.pt', directory/'checkpoint.pt')
        if sha256_file(directory/'checkpoint.pt') != identity['checkpoint_sha256']:
            raise ValueError('perception source bytes changed')
        run = read(Path(ready['perception_run'])/'run.json')
        save(directory/'release.json', dict(schema_version='public-perception-release-1',
            version=version, architecture='TwinLiteNetPlus Medium', checkpoint='checkpoint.pt',
            perception_weights='model_state_dict', inference_only=True, perception_identity=identity,
            parent_version='m-v6-r2-20261128', training_rows=run['new_rows']+run['replay_rows'],
            original_adoption_decision_sha256=sha256_file(args.decision),
            checkpoint_storage='Exact inference-only endpoint bytes; no optimizer or membership ledger',
            scope='Same-map offline-confirmed inference release. Continued training needs the complete external replay ledger.'))
        registry['releases'][version] = dict(kind='adaptation', checkpoint_sha256=identity['checkpoint_sha256'],
            adaptation_run_sha256=identity['adaptation_run_sha256'], parent_version='m-v6-r2-20261128',
            repository_model_release=release_relative,
            repository_release_manifest_sha256=sha256_file(directory/'release.json'),
            confirmation=dict(freeze_sha256=sha256_file(args.freeze), decision_sha256=sha256_file(args.decision)),
            scope='Prospectively selected neural endpoint; same-map confirmation, not a new-city guarantee.')
    review_relative = 'models/review/'+args.runtime_version
    review_root = root/review_relative
    if review_root.exists():
        raise ValueError('preserve an existing review runtime')
    bundle_pins = {}
    for family, source in ready['bundles'].items():
        source = Path(source)
        copy_bundle(source, review_root/family, identity)
        bundle_pins[family] = dict(path=review_relative+'/'+family,
            bundle_manifest_sha256=sha256_file(source/'bundle_manifest.json'))
    shutil.copyfile(event_source, review_root/'recording_policy.json')
    verify_recording(review_root/'recording_policy.json', review_root/'primary')
    save(review_root/'adoption.json', dict(version='published-adoption-projection-1',
        online_review_name=name, perception_identity=identity,
        new_online_pipeline_accepted=True, source_decision_sha256=sha256_file(args.decision),
        source_freeze_sha256=sha256_file(args.freeze), publication_only=True,
        live_connection_completed=False, automatic_training_admission=False))
    catalog_path = root/'models/catalog.json'
    catalog = read(catalog_path)
    history = catalog.get('historical_runtimes', [])
    old_bundles = {'primary':dict(path=catalog['reference_review_bundle'],
        bundle_manifest_sha256=catalog['review_bundle_manifest_sha256'])}
    old_bundles.update({{'GP_only':'GP','RF_only':'RF'}.get(k,k):v
                        for k,v in catalog.get('comparison_review_bundles',{}).items()})
    old_runtime = dict(perception_release=catalog['perception_release'], review_bundles=old_bundles)
    if old_runtime not in history:
        history.append(old_runtime)
    catalog.update(perception_version=version, perception_release=release_relative,
        reference_review_bundle=bundle_pins['primary']['path'],
        review_bundle_manifest_sha256=bundle_pins['primary']['bundle_manifest_sha256'],
        reference_adoption=review_relative+'/adoption.json', historical_runtimes=history,
        comparison_review_bundles={k:v for k,v in bundle_pins.items() if k!='primary'},
        reference_status='Offline accepted, identity-matched final-cycle release. Live integration is recorded separately.')
    registry['active_development_version'] = version
    save(registry_path, registry)
    save(catalog_path, catalog)
    manifest = dict(version='online-review-runtime-1', runtime_version=args.runtime_version,
        perception_release=release_relative, review_root=review_relative,
        event_policy=review_relative+'/recording_policy.json',
        perception_identity=identity, bundle_manifest_sha256=bundle_pins['primary']['bundle_manifest_sha256'],
        recording_policy_sha256=sha256_file(review_root/'recording_policy.json'),
        source_adoption_decision_sha256=sha256_file(args.decision),
        automatic_training_admission=False, uses_online_ground_truth=False)
    save(root/'models/online/current.json', manifest)
    save(args.output, dict(version='runtime-publication-receipt-1',
        published_utc=datetime.now(timezone.utc).isoformat(), perception_version=version,
        runtime_version=args.runtime_version, perception_identity=identity,
        catalog_sha256=sha256_file(catalog_path), registry_sha256=sha256_file(registry_path),
        online_manifest_sha256=sha256_file(root/'models/online/current.json'),
        source_decision_sha256=sha256_file(args.decision), source_sha256=sha256_file(Path(__file__)),
        exact_frozen_bytes=True, live_test_completed=False))
    print('PUBLISHED OFFLINE RUNTIME', version, args.runtime_version, flush=True)


if __name__ == '__main__':
    main()

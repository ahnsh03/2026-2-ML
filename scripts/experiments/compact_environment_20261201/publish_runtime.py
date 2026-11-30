"""Publish exact frozen compact artifacts; activation requires confirmation.

An experimental manifest remains available when the prospective gates fail.
Publication never edits the frozen policy, retrains a model, or changes NN
weights. A separate native-camera receipt is required to change the default.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import re
import shutil

from common.bridge import sha256_file
from quality_estimation.event_runtime import event_runtime
from quality_estimation.support_aware_review import SupportAwareReview
from scripts.experiments.visibility_cycle_20261130.freeze_policy import verify


ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.publishing')
    if temporary.exists():
        raise ValueError('preserve an interrupted publication: ' + str(temporary))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def copy_verified(source, destination, identity):
    source = Path(source)
    model = SupportAwareReview(source, perception_identity=identity)
    if destination.exists():
        raise ValueError('preserve an existing versioned bundle')
    for name in ['bundle_manifest.json', *model.spec['artifact_sha256']]:
        src = (source / name).resolve()
        src.relative_to(source.resolve())
        dst = (destination / name).resolve()
        dst.relative_to(destination.resolve())
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256_file(src) != sha256_file(dst):
            raise ValueError('published bytes differ: ' + name)
    # A completion receipt is outside the immutable manifest inventory.
    (destination / '_SUCCESS').write_text(sha256_file(destination / 'bundle_manifest.json') + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['freeze', 'scientific-repo', 'assessment', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--native-evidence', type=Path)
    p.add_argument('--version', required=True)
    p.add_argument('--activate', action='store_true')
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}', a.version):
        raise ValueError('simple version name required')
    if a.output.exists():
        raise ValueError('preserve an existing publication receipt')
    freeze = verify(a.freeze, a.scientific_repo)
    report = read(a.assessment / 'summary.json')
    if (report['freeze_sha256'] != sha256_file(a.freeze)
            or (a.assessment / '_SUCCESS').read_text().strip() != sha256_file(a.assessment / 'summary.json')
            or report['prediction_uses_GT'] is not False
            or report['prediction_uses_simulator_clock_or_weather'] is not False):
        raise ValueError('completed prospective assessment required')
    native = read(a.native_evidence) if a.native_evidence else None
    digest = freeze['candidates']['primary']['bundle_manifest_sha256']
    if a.activate and (not report['decision']['accepted'] or not native
            or native.get('passed') is not True
            or native.get('bundle_manifest_sha256') != digest
            or native.get('uses_GT') is not False
            or native.get('observer_emits_vehicle_commands') is not False):
        raise ValueError('activation requires accepted confirmation and matching native RGB validation')
    if a.activate:
        entry = freeze['candidates']['primary']
        if (native.get('actual_native_ROS_RGB') is not True
                or native.get('event_RGB_bytes_verified') is not True
                or native.get('normal_recovery_verified') is not True
                or native.get('idle_RGB_files_written') != 0
                or native.get('GT_audit_requests') != 0
                or native.get('recording_policy_sha256') != sha256_file(Path(entry['recording_policy']))
                or native.get('exploration_policy_sha256') != sha256_file(
                    Path(entry['bundle']).parent / 'exploration_policy.json')):
            raise ValueError('activation requires the frozen recording rules and verified native event-only recovery')
    relative = 'models/review/' + a.version
    destination = ROOT / relative
    manifest_path = ROOT / 'models/online' / (a.version + '.json')
    if destination.exists() or manifest_path.exists():
        raise ValueError('preserve an existing release and manifest')
    identity = freeze['perception_identity']
    catalog_path, current_path = ROOT / 'models/catalog.json', ROOT / 'models/online/current.json'
    catalog_bytes, current_bytes = catalog_path.read_bytes(), current_path.read_bytes()
    catalog, previous = json.loads(catalog_bytes), json.loads(current_bytes)
    if previous['perception_identity'] != identity:
        raise ValueError('this experiment must keep the current perception release fixed')
    legacy = freeze['candidates']['legacy']
    if (previous['bundle_manifest_sha256'] != legacy['bundle_manifest_sha256']
            or previous['recording_policy_sha256'] != sha256_file(Path(legacy['recording_policy']))):
        raise ValueError('the online baseline changed since freezing; preserve the newer runtime')
    pins = {}
    for name, key in [('primary', 'primary'), ('common_reference', 'same_GP_global')]:
        entry = freeze['candidates'][key]
        copy_verified(entry['bundle'], destination / name, identity)
        pins[name] = dict(path=relative + '/' + name,
            bundle_manifest_sha256=entry['bundle_manifest_sha256'],
            independent_confirmation_evaluated=True,
            control_scope='Frozen same-map quality-location confirmation; no NN-training geography independence claim.')
    entry = freeze['candidates']['primary']
    for source, name in [(Path(entry['recording_policy']), 'recording_policy.json'),
                         (Path(entry['bundle']).parent / 'exploration_policy.json', 'exploration_policy.json')]:
        shutil.copyfile(source, destination / name)
        if sha256_file(source) != sha256_file(destination / name):
            raise ValueError('recording policy bytes changed')
    primary_spec = json.loads((destination / 'primary/bundle_manifest.json').read_text())
    gate = json.loads((destination / 'primary/conditional_iou.json').read_text())
    adoption = dict(version='compact-environment-adoption-1', activated=a.activate,
        prospective_gates_passed=report['decision']['accepted'], gates=report['decision'],
        source_freeze_sha256=sha256_file(a.freeze),
        source_assessment_sha256=sha256_file(a.assessment / 'summary.json'),
        native_evidence_sha256=sha256_file(a.native_evidence) if a.native_evidence else None,
        perception_identity=identity, quality_columns=len(primary_spec['quality_columns']),
        error_columns=len(primary_spec['error_columns']),
        error_GP_role='diagnostic' if gate.get('guard_kind') == 'none' else 'guard',
        default_GT_audit_recording_enabled=False, automatic_training_admission=False,
        scope='Frozen policy bytes retain their candidate metadata; adoption is this separate receipt. Physical normality and unseen-road coverage are not established.')
    save(destination / 'adoption.json', adoption)
    pointer = dict(version='online-review-runtime-1', runtime_version=a.version,
        perception_release=previous['perception_release'], review_root=relative,
        event_policy=relative + '/recording_policy.json',
        exploration_policy=relative + '/exploration_policy.json', perception_identity=identity,
        bundle_manifest_sha256=digest,
        recording_policy_sha256=sha256_file(destination / 'recording_policy.json'),
        exploration_policy_sha256=sha256_file(destination / 'exploration_policy.json'),
        source_adoption_decision_sha256=sha256_file(destination / 'adoption.json'),
        default_GT_audit_recording_enabled=False, automatic_training_admission=False,
        uses_online_ground_truth=False, experimental_only=not a.activate)
    if a.activate:
        old = dict(perception_release=catalog['perception_release'], review_bundles={
            'primary': dict(path=catalog['reference_review_bundle'],
                bundle_manifest_sha256=catalog['review_bundle_manifest_sha256']),
            **{{'GP_only': 'GP', 'RF_only': 'RF'}.get(k, k): v
               for k, v in catalog.get('comparison_review_bundles', {}).items()}})
        history = list(catalog.get('historical_runtimes', []))
        if old not in history:
            history.append(old)
        archive = ROOT / 'models/online/history' / (previous['runtime_version'] + '.json')
        if archive.exists() and archive.read_bytes() != current_bytes:
            raise ValueError('historical pointer differs')
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            archive.write_bytes(current_bytes)
        catalog.update(reference_review_bundle=pins['primary']['path'],
            review_bundle_manifest_sha256=digest, reference_adoption=relative + '/adoption.json',
            historical_runtimes=history, comparison_review_bundles={'common_reference': pins['common_reference']},
            reference_status='Compact RGB/predicted-IoU research default passed frozen same-map gates and native RGB functional QA; reopened fitting roles and physical-visibility limits are reported separately.')
        catalog.pop('online_operational_evidence', None)
    else:
        # This registry also retains nondefault research sessions for replay;
        # the status explicitly says the policy was never the default.
        history = list(catalog.get('historical_runtimes', []))
        history.append(dict(perception_release=previous['perception_release'],
            review_bundles=pins, adoption_status='experimental_never_default'))
        catalog['historical_runtimes'] = history
    try:
        save(catalog_path, catalog)
        save(manifest_path, pointer)
        event_runtime(manifest_path, ROOT)
        SupportAwareReview(destination / 'primary', perception_identity=identity).verify_unchanged()
        SupportAwareReview(destination / 'common_reference', perception_identity=identity).verify_unchanged()
        if a.activate:
            save(current_path, pointer)
        event_runtime(current_path, ROOT)
        verify(a.freeze, a.scientific_repo)
    except BaseException:
        catalog_path.write_bytes(catalog_bytes)
        current_path.write_bytes(current_bytes)
        raise  # Preserve the incomplete candidate files for diagnosis.
    save(a.output, dict(version='compact-runtime-publication-1',
        published_utc=datetime.now(timezone.utc).isoformat(), activated=a.activate,
        runtime_version=a.version, current_pointer_changed=a.activate,
        previous_runtime=previous['runtime_version'], bundle_manifest_sha256=digest,
        catalog_sha256=sha256_file(catalog_path), current_sha256=sha256_file(current_path),
        source_sha256=sha256_file(Path(__file__)), adoption=adoption))
    print('COMPACT RUNTIME PUBLISHED', a.version, 'activated=', a.activate, flush=True)


if __name__ == '__main__':
    main()

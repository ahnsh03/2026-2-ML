"""Failed evidence must not change the running model catalog or pointer."""
import json
import sys
import pytest
from common.bridge import sha256_file
from scripts.experiments.compact_environment_20261201 import publish_runtime as publish


@pytest.mark.parametrize('accepted,native_change', [
    (False, {}),
    (True, None),
    (True, {'passed': False}),
    (True, {'bundle_manifest_sha256': 'different-model'}),
    (True, {'uses_GT': True}),
    (True, {'observer_emits_vehicle_commands': True}),
])
def test_unconfirmed_or_mismatched_native_evidence_cannot_activate(tmp_path, monkeypatch,
                                                                accepted, native_change):
    root = tmp_path / 'repo'
    (root / 'models/online').mkdir(parents=True)
    (root / 'models/catalog.json').write_text('{"existing":true}\n')
    (root / 'models/online/current.json').write_text('{"existing":true}\n')
    before = {str(f.relative_to(root)): f.read_bytes() for f in root.rglob('*') if f.is_file()}
    freeze = tmp_path / 'freeze.json'
    freeze.write_text('{}')
    assessment = tmp_path / 'assessment'
    assessment.mkdir()
    (assessment / 'summary.json').write_text(json.dumps(dict(
        freeze_sha256=sha256_file(freeze), prediction_uses_GT=False,
        prediction_uses_simulator_clock_or_weather=False, decision=dict(accepted=accepted))))
    (assessment / '_SUCCESS').write_text(sha256_file(assessment / 'summary.json'))
    native = tmp_path / 'native.json'
    native.write_text(json.dumps(dict(passed=True, bundle_manifest_sha256='bundle',
        uses_GT=False, observer_emits_vehicle_commands=False)))
    argv = ['publish_runtime', '--freeze', str(freeze), '--scientific-repo', str(root),
            '--assessment', str(assessment), '--output', str(tmp_path / 'publication.json'),
            '--version', 'compact-test', '--activate']
    if native_change is not None:
        value = json.loads(native.read_text())
        value.update(native_change)
        native.write_text(json.dumps(value))
        argv += ['--native-evidence', str(native)]
    monkeypatch.setattr(publish, 'ROOT', root)
    monkeypatch.setattr(publish, 'verify', lambda *_: dict(
        candidates={'primary': {'bundle_manifest_sha256': 'bundle'}}))
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(ValueError, match='activation requires accepted confirmation'):
        publish.main()
    after = {str(f.relative_to(root)): f.read_bytes() for f in root.rglob('*') if f.is_file()}
    assert after == before
    assert not (tmp_path / 'publication.json').exists()


@pytest.mark.parametrize('change', [
    {'actual_native_ROS_RGB': False},
    {'event_RGB_bytes_verified': False},
    {'normal_recovery_verified': False},
    {'idle_RGB_files_written': 1},
    {'GT_audit_requests': 1},
    {'recording_policy_sha256': 'other-policy'},
    {'exploration_policy_sha256': 'other-audit'},
])
def test_native_activation_requires_exact_policy_and_event_only_semantics(tmp_path, monkeypatch, change):
    freeze = tmp_path / 'freeze.json'
    freeze.write_text('{}')
    bundle = tmp_path / 'primary'
    bundle.mkdir()
    recording = tmp_path / 'recording_policy.json'
    recording.write_text('{}')
    audit = tmp_path / 'exploration_policy.json'
    audit.write_text('{}')
    assessment = tmp_path / 'assessment'
    assessment.mkdir()
    (assessment / 'summary.json').write_text(json.dumps(dict(
        freeze_sha256=sha256_file(freeze), prediction_uses_GT=False,
        prediction_uses_simulator_clock_or_weather=False, decision=dict(accepted=True))))
    (assessment / '_SUCCESS').write_text(sha256_file(assessment / 'summary.json'))
    native = tmp_path / 'native.json'
    value = dict(passed=True, bundle_manifest_sha256='bundle', uses_GT=False,
        observer_emits_vehicle_commands=False, actual_native_ROS_RGB=True,
        event_RGB_bytes_verified=True, normal_recovery_verified=True,
        idle_RGB_files_written=0, GT_audit_requests=0,
        recording_policy_sha256=sha256_file(recording),
        exploration_policy_sha256=sha256_file(audit))
    value.update(change)
    native.write_text(json.dumps(value))
    monkeypatch.setattr(publish, 'verify', lambda *_: dict(candidates={'primary': dict(
        bundle_manifest_sha256='bundle', recording_policy=str(recording), bundle=str(bundle))}))
    monkeypatch.setattr(sys, 'argv', ['publish_runtime', '--freeze', str(freeze),
        '--scientific-repo', str(tmp_path), '--assessment', str(assessment),
        '--output', str(tmp_path / 'publication.json'), '--version', 'compact-test',
        '--native-evidence', str(native), '--activate'])
    with pytest.raises(ValueError, match='frozen recording rules'):
        publish.main()
    assert not (tmp_path / 'publication.json').exists()

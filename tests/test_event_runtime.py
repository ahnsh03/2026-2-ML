import hashlib
import json

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import quality_estimation.event_runtime as runtime


def fixture(tmp_path):
    bundle = tmp_path / 'review/primary'
    bundle.mkdir(parents=True)
    (bundle / 'bundle_manifest.json').write_text(json.dumps(dict(quality_kind='GP', error_kind='GP')))
    event = tmp_path / 'recording.json'
    event.write_text(json.dumps(dict(continuous_failure_recording=True)))
    audit = tmp_path / 'audit.json'
    value = dict(version='GP-label-acquisition-policy-1', bundle_manifest_sha256='bundle',
        perception_checkpoint_sha256='checkpoint', uses_online_ground_truth=False,
        GT_labels_observed_online=False, declares_perception_failure=False,
        automatic_training_admission=False)
    audit.write_text(json.dumps(value))
    spec = dict(exploration_policy='audit.json',
        exploration_policy_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
        bundle_manifest_sha256='bundle', perception_identity=dict(checkpoint_sha256='checkpoint'))
    paths = dict(event_policy=event, review_root=tmp_path / 'review')
    return spec, paths, audit, value


class EventRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spec, self.paths, self.audit, self.value = fixture(self.root)
        self.mock = patch.object(runtime, 'online_runtime', lambda *_: (self.spec, dict(self.paths)))
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def resolve(self):
        return runtime.event_runtime(self.root / 'current.json', self.root)

    def test_event_runtime_preserves_gt_free_exploration(self):
        result, paths = self.resolve()
        self.assertEqual(result, self.spec)
        self.assertEqual(paths['exploration_policy'], self.audit)

    def test_tampered_audit_is_rejected_before_launch(self):
        self.audit.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed after publication'):
            self.resolve()

    def test_pinned_audit_cannot_change_into_failure_or_online_gt(self):
        self.value['declares_perception_failure'] = True
        self.audit.write_text(json.dumps(self.value))
        self.spec['exploration_policy_sha256'] = hashlib.sha256(self.audit.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'semantics'):
            self.resolve()

    def test_rf_default_is_rejected_by_gp_launch(self):
        (self.paths['review_root'] / 'primary/bundle_manifest.json').write_text(json.dumps(dict(quality_kind='GP', error_kind='RF')))
        with self.assertRaisesRegex(ValueError, 'GP quality and GP review'):
            self.resolve()

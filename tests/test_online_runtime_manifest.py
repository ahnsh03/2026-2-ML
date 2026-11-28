import json
from pathlib import Path
import tempfile
import unittest

from common.bridge import sha256_file
from quality_estimation.perception_identity import baseline_identity
from quality_estimation.runtime_catalog import online_runtime


class OnlineRuntimeManifestTests(unittest.TestCase):
    def fixture(self, root):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        release=root/'models/perception/checked'
        release.mkdir(parents=True)
        (release/'checkpoint.pt').write_bytes(b'inference-only-fixture')
        identity=dict(baseline_identity(),kind='adaptation',
            checkpoint_sha256=sha256_file(release/'checkpoint.pt'),adaptation_run_sha256='b'*64)
        write(release/'release.json',dict(schema_version='public-perception-release-1',version='checked',
            perception_identity=identity,perception_weights='model_state_dict',inference_only=True,checkpoint='checkpoint.pt'))
        write(root/'config/perception_releases.json',dict(schema_version='perception-development-releases-1',
            releases={'checked':dict(kind='adaptation',checkpoint_sha256=identity['checkpoint_sha256'],
                adaptation_run_sha256=identity['adaptation_run_sha256'],
                repository_release_manifest_sha256=sha256_file(release/'release.json'))}))
        bundle=root/'models/review/checked/primary'
        write(bundle/'bundle_manifest.json',dict(perception_identity=identity))
        write(bundle/'policy.json',dict(mode='supported_utility'))
        digest=sha256_file(bundle/'bundle_manifest.json')
        write(root/'models/catalog.json',dict(reference_review_bundle='models/review/checked/primary',
            review_bundle_manifest_sha256=digest))
        event=bundle.parent/'recording.json'
        write(event,dict(bundle_manifest_sha256=digest,
            perception_checkpoint_sha256=identity['checkpoint_sha256'],review_policy_sha256=sha256_file(bundle/'policy.json'),
            uses_online_ground_truth=False,automatic_training_admission=False))
        manifest=root/'models/online/current.json'
        spec=dict(version='online-review-runtime-1',perception_release='models/perception/checked',
            review_root='models/review/checked',event_policy='models/review/checked/recording.json',
            perception_identity=identity,bundle_manifest_sha256=digest,recording_policy_sha256=sha256_file(event))
        write(manifest,spec)
        return manifest,event,spec

    def test_model_bound_manifest_resolves(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);manifest,event,spec=self.fixture(root)
            result,paths=online_runtime(manifest,root)
            self.assertEqual(result,spec)
            self.assertEqual(paths['event_policy'],event)

    def test_changed_recording_threshold_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);manifest,event,_=self.fixture(root)
            changed=json.loads(event.read_text());changed['entry_score']=0
            event.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'identity differs'):
                online_runtime(manifest,root)

    def test_mismatched_perception_or_escaped_path_is_rejected(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);manifest,_,spec=self.fixture(root)
            spec['perception_identity']['checkpoint_sha256']='f'*64
            manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'identity differs'):
                online_runtime(manifest,root)
            spec['review_root']='../outside'
            manifest.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):online_runtime(manifest,root)


if __name__=='__main__':unittest.main()

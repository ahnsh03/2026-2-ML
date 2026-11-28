import hashlib,json,tempfile,unittest
from pathlib import Path
from quality_estimation.runtime_catalog import verify_repository_bundle,resolve_replay_runtime

class RuntimeCatalogTest(unittest.TestCase):
    def test_historical_runtime_keeps_old_replays_bound_to_their_original_model(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);old=root/'models/perception/old';old.mkdir(parents=True)
            identity=dict(checkpoint_sha256='a'*64)
            (old/'release.json').write_text(json.dumps(dict(perception_identity=identity)))
            historical=dict(perception_release='models/perception/old',review_bundles={'primary':dict(path='models/review/old/primary',bundle_manifest_sha256='b'*64)})
            catalog=dict(reference_review_bundle='models/review/new/primary',review_bundle_manifest_sha256='c'*64,perception_release='models/perception/new',historical_runtimes=[historical])
            (root/'models/catalog.json').write_text(json.dumps(catalog))
            context=dict(perception_identity=identity,bundle_manifest_sha256={'primary':'b'*64})
            result=resolve_replay_runtime(context,root)
            self.assertEqual(result['review_root'],'models/review/old');self.assertTrue(result['primary_only'])
            context['perception_identity']={'checkpoint_sha256':'d'*64}
            with self.assertRaises(ValueError):resolve_replay_runtime(context,root)

    def test_historical_pins_still_reject_changed_model_manifests(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);bundle=root/'models/review/old/primary';bundle.mkdir(parents=True)
            manifest=bundle/'bundle_manifest.json';manifest.write_text('{}')
            historical=dict(perception_release='models/perception/old',review_bundles={'primary':dict(path='models/review/old/primary',bundle_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())})
            (root/'models/catalog.json').write_text(json.dumps(dict(reference_review_bundle='models/review/new/primary',review_bundle_manifest_sha256='a'*64,historical_runtimes=[historical])))
            verify_repository_bundle(bundle,root);manifest.write_text('{"changed":true}')
            with self.assertRaises(ValueError):verify_repository_bundle(bundle,root)
    def test_changed_manifest_requires_a_new_registered_release(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);bundle=root/'models/review/reference';bundle.mkdir(parents=True);manifest=bundle/'bundle_manifest.json';manifest.write_text('{}')
            (root/'models/catalog.json').write_text(json.dumps(dict(reference_review_bundle='models/review/reference',review_bundle_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
            verify_repository_bundle(bundle,root);manifest.write_text('{"changed":true}')
            with self.assertRaises(ValueError):verify_repository_bundle(bundle,root)
    def test_unregistered_repository_model_is_not_auto_used(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);(root/'models').mkdir();(root/'models/catalog.json').write_text(json.dumps(dict(reference_review_bundle='models/review/reference',review_bundle_manifest_sha256='a'*64)))
            with self.assertRaises(ValueError):verify_repository_bundle(root/'models/review/unregistered',root)

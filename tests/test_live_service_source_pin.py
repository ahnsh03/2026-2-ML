import hashlib,tempfile,unittest
from pathlib import Path
from quality_estimation.ros_event_monitor import verify_service_source


class LiveSourcePinTest(unittest.TestCase):
    def test_updated_mounted_code_cannot_reuse_the_old_gpu_service(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p=root/'inference.py';p.write_text('verified code')
            context=dict(implementation_sha256={'inference.py':hashlib.sha256(p.read_bytes()).hexdigest()})
            verify_service_source(context,root)
            p.write_text('updated code')
            with self.assertRaisesRegex(ValueError,'restart data-flywheel-inference'):
                verify_service_source(context,root)

    def test_missing_or_escaped_source_inventory_is_rejected(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)
            with self.assertRaises(ValueError):verify_service_source({},root)
            with self.assertRaises(ValueError):verify_service_source(dict(implementation_sha256={'../escaped.py':'a'*64}),root)
            with self.assertRaisesRegex(ValueError,'restart data-flywheel-inference'):
                verify_service_source(dict(implementation_sha256={'missing.py':'a'*64}),root)


if __name__=='__main__':unittest.main()

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class OnlineEntrySafetyTests(unittest.TestCase):
    def test_fixture_policy_rejection_cannot_be_hidden_by_process_substitution(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); tools = root/'bin'; tools.mkdir()
            docker = tools/'docker'
            docker.write_text('#!/bin/sh\ntouch "'+str(root/'docker_called')+'"\nexit 97\n')
            docker.chmod(0o755)
            manifest = root/'runtime.json'
            manifest.write_text(json.dumps(dict(version='online-review-runtime-1',
                perception_release='models/examples', review_root='models/examples',
                event_policy='tests/fixtures/recording_test_only.json')))
            env = dict(os.environ, ML_LOCAL_ENV=str(root/'absent.env'),
                ML_ONLINE_MANIFEST=str(manifest), ML_SHADOW_ROOT=str(root/'sessions'),
                PATH=str(tools)+':'+os.environ['PATH'])
            result = subprocess.run(['bash', str(repo/'scripts/online.sh'), 'start'],
                                    env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse((root/'docker_called').exists())
            self.assertFalse((root/'sessions').exists())


if __name__ == '__main__': unittest.main()

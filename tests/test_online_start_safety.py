import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import shlex


class OnlineEntrySafetyTests(unittest.TestCase):
    def test_event_only_release_cannot_start_the_historical_idle_archive(self):
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);tools=root/'bin';tools.mkdir()
            docker=tools/'docker';docker.write_text('#!/bin/sh\ntouch '+shlex.quote(str(root/'docker_called'))+'\nexit 97\n');docker.chmod(0o755)
            runtime=json.loads((repo/'models/online/current.json').read_text())
            runtime['exploration_policy']=runtime.get('exploration_policy','event-only-marker')
            manifest=root/'runtime.json';manifest.write_text(json.dumps(runtime))
            env=dict(os.environ,ML_LOCAL_ENV=str(root/'absent.env'),ML_ONLINE_MANIFEST=str(manifest),
                ML_SHADOW_ROOT=str(root/'sessions'),PATH=str(tools)+':'+os.environ['PATH'])
            result=subprocess.run(['bash',str(repo/'scripts/online.sh'),'start'],env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertIn('roslaunch ml_quality_monitor online.launch',result.stderr)
            self.assertFalse((root/'docker_called').exists())
            self.assertFalse((root/'sessions').exists())

    def test_latest_export_respects_root_override_and_checks_session_before_docker(self):
        repo=Path(__file__).resolve().parents[1]
        for stopped,expected in [(False,'Stop the receiver'),(True,'no event-recording policy')]:
            with self.subTest(stopped=stopped),tempfile.TemporaryDirectory()as directory:
                root=Path(directory);sessions=root/'session output';session=sessions/'one'
                (session/'archive').mkdir(parents=True)
                if stopped:(session/'archive/receiver_done.json').write_text('{}')
                (sessions/'active.json').write_text(json.dumps(dict(session=str(session))))
                config=root/'local.env';config.write_text('ML_SHADOW_ROOT='+shlex.quote(str(root/'wrong-root'))+'\n')
                tools=root/'bin';tools.mkdir();docker=tools/'docker'
                docker.write_text('#!/bin/sh\ntouch '+shlex.quote(str(root/'docker_called'))+'\nexit 97\n');docker.chmod(0o755)
                env=dict(os.environ,ML_LOCAL_ENV=str(config),ML_SHADOW_ROOT=str(sessions),
                    PATH=str(tools)+':'+os.environ['PATH'])
                result=subprocess.run(['bash',str(repo/'scripts/online.sh'),'export'],env=env,capture_output=True,text=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr)
                self.assertIn(expected,result.stderr)
                self.assertFalse((root/'docker_called').exists())
                self.assertFalse((session/'exports').exists())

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

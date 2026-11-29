from pathlib import Path
import json
import tempfile
import unittest
import subprocess
import sys
from common.bridge import sha256_file
from quality_estimation.shadow_artifacts import REQUIRED,output_hashes,verify_outputs


class ShadowArtifactTests(unittest.TestCase):
    def session(self,directory,sealed=True):
        root=Path(directory)
        for name in REQUIRED:(root/name).write_bytes(b'original output bytes')
        run=dict(status='complete')
        if sealed:run['artifact_sha256']=output_hashes(root)
        (root/'run.json').write_text(json.dumps(run))
        (root/'_SUCCESS').write_text(sha256_file(root/'run.json')+'\n')
        return root

    def test_later_prediction_edits_are_rejected(self):
        with tempfile.TemporaryDirectory()as directory:
            root=self.session(directory);self.assertTrue(verify_outputs(root))
            (root/'predictions.jsonl').write_text('changed after the run completed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):verify_outputs(root)

    def test_unfinished_outputs_cannot_be_used_as_completed_evidence(self):
        with tempfile.TemporaryDirectory()as directory:
            root=self.session(directory);(root/'_SUCCESS').unlink()
            with self.assertRaisesRegex(ValueError,'not complete'):verify_outputs(root)

    def test_legacy_outputs_are_distinguished_from_sealed_outputs(self):
        with tempfile.TemporaryDirectory()as directory:
            root=self.session(directory,sealed=False);self.assertFalse(verify_outputs(root))
            with self.assertRaisesRegex(ValueError,'no sealed artifact inventory'):verify_outputs(root,require_sealed=True)

    def test_direct_cli_used_by_shadow_shell_can_read_a_sealed_session(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)
            for name in REQUIRED:(root/name).write_bytes(b'original output bytes')
            (root/'predictions.jsonl').write_text(json.dumps(dict(sample_id='frame1',batch_rows=1,batch_seconds=.1))+'\n')
            (root/'processed_rgb.jsonl').write_text(json.dumps(dict(sample_id='frame1'))+'\n')
            (root/'run.json').write_text(json.dumps(dict(status='complete',artifact_sha256=output_hashes(root))))
            (root/'_SUCCESS').write_text(sha256_file(root/'run.json')+'\n')
            script=Path(__file__).resolve().parents[1]/'src/quality_estimation/shadow_replay.py'
            output=root/'batch_plan.json'
            subprocess.run([sys.executable,str(script),'--review',str(root),'--output',str(output)],check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(output.read_text())['batch_sizes'],[1])


if __name__=='__main__':unittest.main()

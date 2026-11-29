from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from common.bridge import sha256_file
from quality_estimation.shadow_artifacts import output_hashes
from quality_estimation.shadow_compare import verify


class ShadowCompareTests(unittest.TestCase):
    def write(self,p,name,value):
        (p/name).write_text(json.dumps(value)+'\n')

    def seal(self,p):
        self.write(p,'run.json',dict(status='complete',processed=2,
            context_sha256=sha256_file(p/'context.json'),artifact_sha256=output_hashes(p)))
        (p/'_SUCCESS').write_text(sha256_file(p/'run.json')+'\n')

    def session(self,p):
        p.mkdir();identity=dict(checkpoint_sha256='pinned-model')
        self.write(p,'context.json',dict(perception_identity=identity,
            bundle_manifest_sha256=dict(primary='pinned-review'),feature_columns=['near.intensity'],
            window=100,budget_fraction=.1,implementation_sha256=dict(worker='pinned-source'),
            device='cpu',torch='test',numpy='test',opencv='test',runtime_hardware=dict(device='cpu'),
            runtime_rgb_transform='received JPEG once',quality_training_rgb_input_transform='jpeg90',
            uses_ground_truth=False,emits_vehicle_commands=False,automatic_training_admission=False))
        source=[dict(sample_id=n,expected_sha256=dict(rgb='rgb-'+n))for n in ['a','b']]
        (p/'processed_rgb.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in source))
        pred=[dict(sample_id=v['sample_id'],rgb_sha256=v['expected_sha256']['rgb'],
            perception_identity=identity,review=dict(primary=dict(estimated_iou=.5)),
            uses_ground_truth=False,admission_approved=False,batch_rows=2,
            processed_utc='runtime-only',batch_seconds=.1)for v in source]
        (p/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in pred))
        (p/'candidates.jsonl').write_text('');(p/'inference_skipped.jsonl').write_text('')
        np.savez(p/'features.npz',X=np.array([[.2],[.4]],np.float32),ids=np.array(['a','b']),ordered_features=np.array(['near.intensity']))
        self.seal(p);return p

    def pair(self,d):return self.session(Path(d)/'live'),self.session(Path(d)/'replay')

    def test_exact_reproduction_ignores_only_runtime_timestamps_and_duration(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d);rows=[json.loads(v)for v in(b/'predictions.jsonl').read_text().splitlines()]
            for row in rows:row.update(processed_utc='different time',batch_seconds=.7)
            (b/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in rows));self.seal(b)
            result=verify(a,b)
            self.assertEqual(result['rows'],2);self.assertEqual(result['prediction_max_difference'],0)

    def test_unsealed_later_output_edit_is_rejected(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d);(b/'predictions.jsonl').write_text('later edit')
            with self.assertRaisesRegex(ValueError,'artifact changed'):verify(a,b)

    def test_sealed_feature_difference_or_nan_is_rejected(self):
        for value in [.21,float('nan')]:
            with self.subTest(value=value),tempfile.TemporaryDirectory()as d:
                a,b=self.pair(d)
                np.savez(b/'features.npz',X=np.array([[value],[.4]],np.float32),ids=np.array(['a','b']),ordered_features=np.array(['near.intensity']))
                self.seal(b)
                with self.assertRaises(ValueError):verify(a,b)

    def test_different_model_identity_is_rejected_even_if_predictions_match(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d);c=json.loads((b/'context.json').read_text());c['bundle_manifest_sha256']['primary']='another-model'
            self.write(b,'context.json',c);self.seal(b)
            with self.assertRaisesRegex(ValueError,'different replay contract'):verify(a,b)

    def test_changed_worker_source_is_rejected_even_if_predictions_match(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d);c=json.loads((b/'context.json').read_text());c['source_sha256']='different-worker'
            self.write(b,'context.json',c);self.seal(b)
            with self.assertRaisesRegex(ValueError,'source_sha256'):verify(a,b)

    def test_omitted_completed_frames_are_rejected(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d);run=json.loads((b/'run.json').read_text());run['processed']=3
            self.write(b,'run.json',run);(b/'_SUCCESS').write_text(sha256_file(b/'run.json')+'\n')
            with self.assertRaisesRegex(ValueError,'population count'):verify(a,b)

    def test_forged_gt_or_training_admission_cannot_pass_matching_outputs(self):
        with tempfile.TemporaryDirectory()as d:
            a,b=self.pair(d)
            for p in [a,b]:
                rows=[json.loads(v)for v in(p/'predictions.jsonl').read_text().splitlines()]
                rows[0]['admission_approved']=True
                (p/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in rows));self.seal(p)
            with self.assertRaisesRegex(ValueError,'provenance/admission'):verify(a,b)

if __name__=='__main__':unittest.main()

import unittest
import tempfile
import json
import hashlib
from pathlib import Path
import numpy as np

from scripts.experiments.gp_event_20261130.export_gt_exploration_queue import (
    greedy_information_order, retained_candidates)


class RetainedGTQueueTest(unittest.TestCase):
    def test_next_label_discounts_redundant_anchor_without_label_values(self):
        c = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., .7]])
        result = greedy_information_order(['a', 'b', 'c'], c, .1, 3)
        self.assertEqual([r['index'] for r in result], [0, 2, 1])
        self.assertLess(result[2]['information_gain_nats'], result[0]['information_gain_nats'])

    def test_bad_or_duplicate_candidates_cannot_form_annotation_plan(self):
        for ids, c, budget in [(['a', 'a'], np.eye(2), 1),
                (['a', 'b'], [[1, 2], [2, 1]], 1),
                (['a'], [[1]], 2)]:
            with self.subTest(ids=ids, budget=budget), self.assertRaises(ValueError):
                greedy_information_order(ids, c, .1, budget)

    def test_anchor_model_mismatch_and_path_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / 'session'
            (session / 'review').mkdir(parents=True)
            clip = session / 'archive/events/episode_00001'
            clip.mkdir(parents=True)
            data = b'not-decoded-model-bound-test-payload'
            outside = root / 'outside.jpg'
            outside.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            runtime = dict(perception_identity=dict(checkpoint_sha256='pinned'), bundle_manifest_sha256='bundle')
            response = dict(source_id='anchor', perception_identity=runtime['perception_identity'],
                bundle_manifest_sha256='bundle', uses_ground_truth=False,
                automatic_training_admission=False, rgb_sha256=digest,
                ordered_features=['q'], feature_vector=[.1],
                prediction=dict(estimated_iou=.8, review_score=.7))
            (session / 'status.json').write_text(json.dumps(dict(status='stopped', idle_RGB_files_written=0)))
            (clip / 'frames.jsonl').write_text(json.dumps(dict(source_id='anchor',
                image='../../../../outside.jpg', sha256=digest)) + '\n')
            ledger = session / 'review/predictions.jsonl'
            ledger.write_text(json.dumps(dict(response=response)) + '\n')
            with self.assertRaises(ValueError):
                retained_candidates([session], runtime, root, ['q'])
            response['perception_identity'] = dict(checkpoint_sha256='wrong')
            ledger.write_text(json.dumps(dict(response=response)) + '\n')
            with self.assertRaisesRegex(ValueError, 'different model'):
                retained_candidates([session], runtime, root, ['q'])

"""Protect the deployed GP's conditional IoU gate and its finite-budget replay."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from quality_estimation.joint_review import load_review

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'models/review/gp-cumulative-joint28-20261208/primary'


class JointStreamReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gp = load_review(BUNDLE)

    def test_shared_model_gate_priority_and_backfill(self):
        mean = np.tile([.60, .9, .4, .5], (4, 1))
        # An estimate exactly at the OOD cutoff is outside the strict gate.
        cov = np.repeat(np.eye(4)[None] * .01, 4, axis=0)
        env = dict(environment_cluster=np.array([0, 2, 3, 4]),
                   environment_ood=np.array([False, False, False, True]))
        with patch.object(self.gp.model, 'predict', return_value=(mean, cov)), \
             patch.object(self.gp.environment, 'predict', return_value=env):
            pred = self.gp.predict(np.zeros((4, 28)), np.zeros((4, 12)))
        np.testing.assert_array_equal(pred['quality_below_cutoff'], [False, True, True, False])
        np.testing.assert_allclose(pred['review_threshold'], [.50, .70, .70, .60])
        np.testing.assert_allclose(pred['quality_latent_sd'], .1)
        self.assertEqual(pred['review_score'][0], 0)
        self.assertGreater(pred['review_score'][1], 0)
        selected, _, details = self.gp.select_with_features(['a','c','b','d'], pred, 3, None)
        self.assertEqual(selected.tolist(), [2, 1, 3])
        self.assertEqual(details['reasons'], ['gated_utility','gated_utility','budget_backfill'])

    def test_parent_selector_cannot_be_used_for_child(self):
        parent = dict(self.gp.identity, checkpoint_sha256='811ea44ca9b6da505759c4be6e9d283fed308b0460873c085936070196169644')
        with self.assertRaisesRegex(ValueError, 'does not match perception'):
            load_review(BUNDLE, perception_identity=parent)

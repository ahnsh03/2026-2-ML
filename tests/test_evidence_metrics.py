import unittest
import numpy as np
from quality_estimation.evidence_metrics import quality_summary, binary_review_summary, verify_paired_ids
from quality_estimation.calibrate_recording import conservative_upper_cutoff


class EvidenceMetricsTests(unittest.TestCase):
    def test_undefined_gt_is_not_counted_as_perfect(self):
        result = quality_summary([np.nan, .4, .8], [.9, .5, .6], ['a', 'b', 'b'])
        self.assertEqual(result['undefined_gt_rows'], 1)
        self.assertAlmostEqual(result['road_macro_mae'], .15)
        self.assertIsNone(quality_summary([np.nan], [.9], ['a'])['frame_mae'])

    def test_malformed_prediction_cannot_be_reported(self):
        for value in [np.nan, np.inf, 1.1]:
            with self.assertRaises(ValueError): quality_summary([.5], [value], ['a'])

    def test_high_prevalence_budget_ceiling_is_explicit(self):
        result = binary_review_summary(np.array([True]*8+[False]*2), np.array([True]+[False]*9))
        self.assertEqual(result['recall'], .125)
        self.assertEqual(result['recall_ceiling_at_budget'], .125)
        self.assertEqual(result['fraction_of_attainable_events'], 1.)

    def test_empty_review_and_no_positives_remain_undefined(self):
        result = binary_review_summary(np.array([False]), np.array([False]))
        self.assertIsNone(result['recall']); self.assertIsNone(result['precision'])

    def test_pairing_checks_order_and_duplicates(self):
        for left, right in [(['a','b'], ['b','a']), (['a','a'], ['a','a'])]:
            with self.assertRaises(ValueError): verify_paired_ids(left, right)

    def test_cutoff_ties_do_not_exceed_the_normal_frame_budget(self):
        normals = np.r_[np.zeros(90), np.ones(10)]
        threshold = conservative_upper_cutoff(normals, .1)
        self.assertLessEqual(float(np.mean(normals >= threshold)), .1)
        for values in [[0.]*29, [np.nan]*40]:
            with self.assertRaises(ValueError): conservative_upper_cutoff(values, .1)

    def test_cutoff_does_not_turn_batch_rounding_of_a_tie_into_a_trigger(self):
        normals=np.full(100,.2)
        cutoff=conservative_upper_cutoff(normals,.1)
        self.assertGreater(cutoff,np.nextafter(.2,np.inf))
        self.assertLess(cutoff,.2+1e-8)


if __name__ == '__main__': unittest.main()

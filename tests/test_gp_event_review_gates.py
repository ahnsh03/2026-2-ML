import unittest

from scripts.experiments.gp_event_20261130.assess_review import judge


class GPEventReviewGatesTest(unittest.TestCase):
    def setUp(self):
        self.gates = dict(review=dict(maximum_defined_quality_road_macro_MAE=.1,
            minimum_empirical_interval90_coverage=.8,
            minimum_weighted_error_recall_to_random_mean_ratio=1.5),
            neural=dict(minimum_whole_quality_supported_rows_per_road=20))

    def test_clear_quality_and_selection_can_pass(self):
        self.assertTrue(judge(.06,.9,.22,.1,dict(a=100,b=100),self.gates)['passes'])

    def test_a_high_recall_cannot_hide_bad_quality_or_an_empty_road(self):
        value=judge(.12,.9,.3,.1,dict(a=100,b=0),self.gates)
        self.assertEqual(value['failed_gates'],['quality_macro_MAE','supported_quality_rows_per_road'])

    def test_undefined_baseline_and_nan_quality_cannot_be_adopted(self):
        value=judge(float('nan'),.9,.2,0,dict(a=100,b=100),self.gates)
        self.assertEqual(value['failed_gates'],['quality_macro_MAE','weighted_recall_vs_random'])

    def test_an_empty_support_inventory_cannot_pass(self):
        value=judge(.06,.9,.22,.1,{},self.gates)
        self.assertEqual(value['failed_gates'],['supported_quality_rows_per_road'])

import unittest

from scripts.summarize_official_r2_reproduction import reproduction_status


class ReproductionReportStatusTest(unittest.TestCase):
    def test_clean_run_does_not_require_a_historical_failure(self):
        self.assertEqual(reproduction_status(dict(failures=[],selection_ids_order_reasons_equal=True)),'matched')

    def test_feature_warning_is_preserved_without_becoming_an_adoption_waiver(self):
        self.assertEqual(reproduction_status(dict(failures=['features.X'],selection_ids_order_reasons_equal=True)),
                         'completed_with_reported_feature_tolerance_deviation')

    def test_operational_or_nonfinite_differences_are_rejected(self):
        for failure in ['prediction.estimated_iou','features.X.nonfinite','run.perception_identity']:
            with self.assertRaises(ValueError):
                reproduction_status(dict(failures=[failure],selection_ids_order_reasons_equal=True))
        with self.assertRaises(ValueError):
            reproduction_status(dict(failures=[],selection_ids_order_reasons_equal=False))

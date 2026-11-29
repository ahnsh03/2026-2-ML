import copy
import unittest

from scripts.experiments.gp_event_20261130.report import aggregates, verify_neural_numbers


class ReportEvidenceTests(unittest.TestCase):
    def fixture(self):
        freeze = dict(gates=dict(neural=dict(
            minimum_supported_road_macro_iou_gain=.003,
            minimum_nonworse_supported_road_fraction=2/3,
            maximum_any_supported_road_iou_drop=.03,
            maximum_near_supported_event_rate_increase=.01,
            minimum_whole_quality_supported_rows_per_road=20)),
            perception_models=dict(selected=dict(perception_identity='child'),
                                   parent_r2=dict(perception_identity='parent')))
        before = dict(supported_road_macro_iou=.5, near_supported_error_rate=.2,
                      supported_by_road=dict(a=.5, b=.5, c=.5))
        after = dict(supported_road_macro_iou=.6, near_supported_error_rate=.1,
                     supported_by_road=dict(a=.6, b=.6, c=.6))
        result = dict(parent=before, selected=after, supported_rows_by_road=dict(a=30, b=30, c=30),
                      passes=True, failed_gates=[], road_macro_iou_gain=.6-.5,
                      by_road_iou_gain={v: .6-.5 for v in 'abc'}, nonworse_road_fraction=1.)
        return freeze, result

    def test_a_stale_success_flag_cannot_hide_near_error_regression(self):
        freeze, result = self.fixture()
        verify_neural_numbers(freeze, result)
        result['selected']['near_supported_error_rate'] = .4
        with self.assertRaisesRegex(ValueError, 'numerical gates'):
            verify_neural_numbers(freeze, result)

    def test_an_unsupported_planned_road_cannot_disappear_from_the_report(self):
        freeze, result = self.fixture()
        result['supported_rows_by_road']['c'] = 0
        with self.assertRaisesRegex(ValueError, 'numerical gates'):
            verify_neural_numbers(freeze, result)

    def test_public_projection_excludes_membership_but_preserves_numbers_and_source(self):
        source = dict(selected_ids=['private-frame'], run='/mnt/example/run',
                      nested=dict(mae=.06123, near=71, source_sha256='a'*64))
        original = copy.deepcopy(source)
        value = aggregates(source)
        self.assertEqual(value, dict(nested=source['nested']))
        self.assertEqual(source, original)


if __name__ == '__main__':
    unittest.main()

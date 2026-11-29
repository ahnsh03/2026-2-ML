from copy import deepcopy
import unittest

from scripts.experiments.gp_event_20261130.choose_latest_perception import judge


class LatestNeuralGatesTest(unittest.TestCase):
    def test_lane_gain_does_not_relax_inherited_marking_class_retention(self):
        base=dict(supported_road_macro_iou=.5,supported_by_road=dict(a=.5,b=.5,c=.5),near_supported_error_rate=.2)
        candidate=dict(supported_road_macro_iou=.53,supported_by_road=dict(a=.53,b=.53,c=.53),near_supported_error_rate=.18)
        retention=dict(pooled_pixel_iou=dict(lane=.9,drivable=.95,white=.9,yellow=.9,stopline=.9))
        worse=deepcopy(retention);worse['pooled_pixel_iou']['stopline']=.88
        gates=dict(minimum_supported_road_macro_iou_gain=.003,minimum_nonworse_supported_road_fraction=2/3,
            maximum_any_supported_road_iou_drop=.03,maximum_near_supported_event_rate_increase=.01,
            original_pooled_lane_iou_max_drop=.005,original_pooled_drivable_iou_max_drop=.003,
            original_pooled_marking_class_iou_max_drop=.01)
        self.assertEqual(judge(base,candidate,retention,worse,gates)['failed_gates'],['original_retention_stopline'])

    def test_mean_improvement_cannot_hide_near_errors_or_retention_loss(self):
        base = dict(supported_road_macro_iou=.5, supported_by_road=dict(a=.6, b=.5, c=.4),
                    near_supported_error_rate=.2)
        retention = dict(pooled_pixel_iou=dict(lane=.9, drivable=.95))
        gates = dict(minimum_supported_road_macro_iou_gain=.003,
            minimum_nonworse_supported_road_fraction=2/3, maximum_any_supported_road_iou_drop=.03,
            maximum_near_supported_event_rate_increase=.01,
            original_pooled_lane_iou_max_drop=.005, original_pooled_drivable_iou_max_drop=.003)
        improved = dict(supported_road_macro_iou=.52, supported_by_road=dict(a=.62, b=.52, c=.42),
                        near_supported_error_rate=.18)
        assert judge(base, improved, retention, retention, gates)['passes']
        worse_near = dict(improved, near_supported_error_rate=.22)
        assert 'near_supported_error_increase' in judge(base, worse_near, retention, retention, gates)['failed_gates']
        worse_retention = deepcopy(retention)
        worse_retention['pooled_pixel_iou']['lane'] = .89
        assert 'original_retention_lane' in judge(base, improved, retention, worse_retention, gates)['failed_gates']


    def test_macro_gain_cannot_hide_two_losing_roads(self):
        base = dict(supported_road_macro_iou=.5, supported_by_road=dict(a=.5, b=.5, c=.5), near_supported_error_rate=.2)
        candidate = dict(supported_road_macro_iou=.52, supported_by_road=dict(a=.58, b=.49, c=.49), near_supported_error_rate=.18)
        retention = dict(pooled_pixel_iou=dict(lane=.9, drivable=.95))
        gates = dict(minimum_supported_road_macro_iou_gain=.003, minimum_nonworse_supported_road_fraction=2/3,
            maximum_any_supported_road_iou_drop=.03, maximum_near_supported_event_rate_increase=.01,
            original_pooled_lane_iou_max_drop=.005, original_pooled_drivable_iou_max_drop=.003)
        assert judge(base, candidate, retention, retention, gates)['failed_gates'] == ['nonworse_road_fraction']

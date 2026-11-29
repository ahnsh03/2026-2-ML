import unittest

from scripts.experiments.gp_event_20261130.refit_selected_review import choose_error_view
from scripts.experiments.gp_event_20261130.assess_neural import condition_bootstrap


class GPEventFeatureChoiceTest(unittest.TestCase):
    def result(self,utility,near):
        return dict(review=dict(utility_road_macro=utility,near_error_road_macro=near))

    def test_core_only_wins_when_both_review_criteria_are_within_tolerance(self):
        self.assertEqual(choose_error_view(self.result(.218,.34),self.result(.22,.345)),'core')
        self.assertEqual(choose_error_view(self.result(.218,.31),self.result(.22,.345)),'support')
        self.assertEqual(choose_error_view(self.result(.20,.345),self.result(.22,.345)),'support')

    def test_missing_error_support_cannot_justify_a_feature_choice(self):
        with self.assertRaises(ValueError):
            choose_error_view(self.result(None,.3),self.result(.2,.3))

    def test_bootstrap_keeps_parent_and_child_in_the_same_condition(self):
        parent=[];selected=[]
        for road in ['a','b','c']:
            for weather in [0,1]:
                row=dict(site=road,weather=weather,hour=13,counts=dict(lane=[40,10,10]))
                parent.append(row)
                selected.append(dict(row,counts=dict(lane=[50,10,0])))
        result=condition_bootstrap(parent,selected,draws=100)
        for value in result['interval95']:self.assertAlmostEqual(value,1/6)

import copy
import unittest
from scripts.experiments.final_cycle_20261129.assess_review import apply_prior_runtime_guards


class PriorRuntimeRetentionTests(unittest.TestCase):
    def fixture(self):
        previous=dict(supported_quality_macro_mae=.05,
            review=dict(utility_road_macro=.3,near_error_road_macro=.4),
            quality_gate=dict(passes=True,failed_gates=[]),review_gate=dict(passes=True,failed_gates=[]))
        return dict(previous_runtime=copy.deepcopy(previous),primary=copy.deepcopy(previous)),dict(
            reference_name='previous_runtime',maximum_supported_quality_macro_mae_increase=.01,
            maximum_utility_road_macro_recall_loss=.01,maximum_near_road_macro_recall_loss=.01,
            scope='Frozen matched-input comparison; reference is not selectable.')

    def test_beating_random_is_insufficient_when_prior_runtime_is_better(self):
        results,rules=self.fixture();results['primary']['review']['utility_road_macro']=.28
        apply_prior_runtime_guards(results,rules)
        self.assertFalse(results['primary']['review_gate']['passes'])
        self.assertIn('previous_runtime_utility_retention',results['primary']['review_gate']['failed_gates'])
        self.assertTrue(results['previous_runtime']['review_gate']['passes'])

    def test_new_guards_do_not_clear_a_preexisting_coverage_failure(self):
        results,rules=self.fixture();results['primary']['quality_gate']=dict(passes=False,failed_gates=['interval90_coverage'])
        apply_prior_runtime_guards(results,rules)
        self.assertFalse(results['primary']['quality_gate']['passes'])
        self.assertEqual(results['primary']['quality_gate']['failed_gates'],['interval90_coverage'])

    def test_quality_and_near_retention_use_distinct_metrics(self):
        results,rules=self.fixture();results['primary']['supported_quality_macro_mae']=.061
        results['primary']['review']['near_error_road_macro']=.389
        apply_prior_runtime_guards(results,rules)
        self.assertIn('previous_runtime_quality_retention',results['primary']['quality_gate']['failed_gates'])
        self.assertIn('previous_runtime_near_retention',results['primary']['review_gate']['failed_gates'])


if __name__=='__main__':unittest.main()

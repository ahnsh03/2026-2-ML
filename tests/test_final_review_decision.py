import copy
import unittest
from scripts.experiments.final_cycle_20261129.select_review import choose


class FinalReviewDecisionTests(unittest.TestCase):
    def candidate(self, tag, utility=.4, roads=None, **settings):
        policy=dict(mode='supported_utility',grouping='global',balanced_floor=0.,beta=0.,information_fraction=0.,information_mode='pointwise')
        policy.update(settings)
        return dict(tag=tag,policy=policy,metrics=dict(utility_road_macro=utility,near_error_road_macro=.5,
            by_road={k:dict(utility=v,near=.5)for k,v in (roads or {'a':utility,'b':utility}).items()}))
    def inputs(self):
        return dict(RF=dict(kind='RF',columns=['a']*74),GP=dict(kind='GP',columns=['a']*67)),dict(
            minimum_complex_policy_utility_gain=.01,minimum_nonworse_road_fraction=2/3,near_recall_max_loss=.01,review_utility_tie=.005)
    def test_ties_use_fixed_preferences_instead_of_execution_timing(self):
        records,rules=self.inputs();cases=[self.candidate('RF'),self.candidate('GP',.399)]
        first,_=choose(copy.deepcopy(cases),records,rules)
        second,_=choose(copy.deepcopy(list(reversed(cases))),records,rules)
        self.assertEqual(first['tag'],'GP');self.assertEqual(second['tag'],'GP')
    def test_environment_gain_on_one_road_cannot_replace_consistent_global_control(self):
        records,rules=self.inputs()
        bad=self.candidate('GP',.42,roads={'a':.3,'b':.54},grouping='cluster')
        selected,_=choose([self.candidate('RF'),bad],records,rules)
        self.assertEqual(selected['tag'],'RF');self.assertIn('road_consistency',bad['eligibility_failures'])
    def test_uncertainty_needs_gain_and_consistency_before_it_can_be_used(self):
        records,rules=self.inputs();cases=[self.candidate('RF'),self.candidate('GP',.42,information_fraction=.1)]
        selected,_=choose(cases,records,rules)
        self.assertEqual(selected['tag'],'GP');self.assertEqual(selected['policy']['information_fraction'],.1)


if __name__=='__main__':unittest.main()

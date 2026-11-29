import unittest
from scripts.experiments.gp_event_20261130.decide_adoption import choose
from scripts.experiments.gp_event_20261130.assess_review import judge


class GPEventAdoptionTest(unittest.TestCase):
    def fixture(self,primary=True,parent=True,neural=True):
        gates=dict(neural=dict(minimum_whole_quality_supported_rows_per_road=20),
            review=dict(maximum_defined_quality_road_macro_MAE=.1,minimum_empirical_interval90_coverage=.8,
                minimum_weighted_error_recall_to_random_mean_ratio=1.5))
        freeze=dict(gates=gates,primary_review_name='selected_GP',parent_review_name='parent_GP',
            perception_models=dict(selected=dict(perception_identity={'version':'child'}),
                parent_r2=dict(perception_identity={'version':'parent'})),
            review_candidates=[dict(name=name,perception_identity={'version':identity},
                bundle=name,bundle_manifest_sha256=name)for name,identity in [('selected_GP','child'),('parent_GP','parent')]])
        results={}
        for name,passes in [('selected_GP',primary),('parent_GP',parent)]:
            mae=.06 if passes else .2
            results[name]=dict(quality_kind='GP',error_kind='GP',supported_quality_road_macro_MAE=mae,
                supported_interval90_road_macro_coverage=.9,review=dict(utility_recall=.25),
                random100_mean=dict(utility_recall=.1),whole_quality_supported_by_road={r:dict(rows=80)for r in ['a','b','c']},
                gates=judge(mae,.9,.25,.1,dict(a=80,b=80,c=80),gates))
        return freeze,dict(passes=neural),dict(results=results)

    def test_joint_neural_and_gp_pass_can_publish_the_selected_pair(self):
        value=choose(*self.fixture())
        self.assertEqual(value['online_review_name'],'selected_GP')
        self.assertTrue(value['neural_development_release_accepted'])

    def test_a_regressor_pass_cannot_promote_a_failed_neural_update(self):
        value=choose(*self.fixture(neural=False))
        self.assertEqual(value['online_review_name'],'parent_GP')
        self.assertFalse(value['neural_development_release_accepted'])

    def test_failed_new_gp_uses_only_the_declared_parent_not_an_rf_control(self):
        value=choose(*self.fixture(primary=False))
        self.assertEqual(value['online_review_name'],'parent_GP')
        self.assertTrue(value['RF_is_diagnostic_only'])

    def test_both_gp_failures_keep_the_online_pointer_but_can_export_accepted_neural_weights(self):
        value=choose(*self.fixture(primary=False,parent=False))
        self.assertFalse(value['new_online_pipeline_accepted'])
        self.assertIsNone(value['online_review_name'])
        self.assertTrue(value['neural_development_release_accepted'])

    def test_a_changed_pass_flag_is_detected(self):
        freeze,neural,review=self.fixture(primary=False)
        review['results']['selected_GP']['gates']['passes']=True
        with self.assertRaisesRegex(ValueError,'frozen criteria'):choose(freeze,neural,review)

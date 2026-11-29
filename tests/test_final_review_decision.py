import copy
import unittest
from scripts.experiments.final_cycle_20261129.select_review import choose
from scripts.experiments.final_cycle_20261129.choose_perception import judge
from scripts.experiments.final_cycle_20261129.report import validate_online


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


class NeuralAdoptionGateTests(unittest.TestCase):
    def inputs(self):
        parent=dict(new_road_macro=.7,new_by_road={'a':.7,'b':.7},
            original_pooled={h:.8 for h in ['lane','drivable','white','yellow','stopline']},
            original_by_view={v:{h:.8 for h in ['lane','drivable']}for v in ['front','left','right']},
            new_near_event_rate=.2,original_near_event_rate=.1)
        candidate=copy.deepcopy(parent);candidate['new_road_macro']=.72;candidate['new_by_road']={'a':.72,'b':.72}
        design=dict(neural_dev_selection=dict(minimum_new_dev_iou_gain=.005,new_road_max_iou_drop=.03,
            old_retention_lane_iou_max_drop=.005,old_retention_drivable_iou_max_drop=.003,
            old_retention_marking_class_max_drop=.01),
            confirmation_gates=dict(supported_near_event_rate_max_increase=.01))
        return parent,candidate,design
    def test_large_average_gain_cannot_hide_a_bad_road(self):
        p,c,d=self.inputs();c['new_by_road']={'a':.85,'b':.66};c['new_road_macro']=.755
        self.assertIn('worst_new_road',judge(p,c,d)['failed_gates'])
    def test_whole_image_gain_cannot_hide_more_near_errors(self):
        p,c,d=self.inputs();c['new_near_event_rate']=.212
        self.assertIn('new_near_event_rate',judge(p,c,d)['failed_gates'])
    def test_retention_loss_blocks_an_improved_new_environment(self):
        p,c,d=self.inputs();c['original_pooled']['lane']=.794
        self.assertIn('original_lane',judge(p,c,d)['failed_gates'])
    def test_improvement_with_retention_and_near_guards_passes(self):
        self.assertTrue(judge(*self.inputs())['passes'])


class OnlineEvidenceTests(unittest.TestCase):
    def inputs(self):
        prior=dict(name='previous_runtime',perception_identity=dict(checkpoint_sha256='parent'),bundle_manifest_sha256='prior-bundle')
        freeze=dict(review_candidates=[prior]);decision=dict(new_online_pipeline_accepted=False)
        live=dict(actual_gpu_test=True,actual_simulator=True,observer_emits_vehicle_commands=False,
            physical_wheel_input_test=False,received_messages=200,scored_frames=10,clips=1,
            perception_identity=prior['perception_identity'],bundle_manifest_sha256=prior['bundle_manifest_sha256'])
        return freeze,decision,live

    def test_retained_reference_is_bound_just_as_strictly_as_new_adoption(self):
        freeze,decision,live=self.inputs();validate_online(freeze,decision,live)
        live['bundle_manifest_sha256']='another-bundle'
        with self.assertRaisesRegex(ValueError,'different accepted or retained'):validate_online(freeze,decision,live)

    def test_new_adoption_cannot_use_the_old_runtime_live_report(self):
        freeze,decision,live=self.inputs()
        decision.update(new_online_pipeline_accepted=True,online_perception_identity=dict(checkpoint_sha256='new'),online_bundle_manifest_sha256='new-bundle')
        with self.assertRaisesRegex(ValueError,'different accepted or retained'):validate_online(freeze,decision,live)

    def test_impossible_or_nonfinite_online_counts_are_rejected(self):
        for field,value in [('scored_frames',201),('clips',-1),('clips',float('nan')),('scored_frames',True)]:
            with self.subTest(field=field,value=value):
                freeze,decision,live=self.inputs();live[field]=value
                with self.assertRaises(ValueError):validate_online(freeze,decision,live)
        for field,value in [('scored_frames',201),('clips',float('nan')),('received_messages',True)]:
            with self.subTest(additional_field=field,value=value):
                freeze,decision,live=self.inputs();live['additional_driving_session']=dict(received_messages=200,scored_frames=10,clips=1)
                live['additional_driving_session'][field]=value
                with self.assertRaises(ValueError):validate_online(freeze,decision,live)

    def test_truthy_strings_cannot_be_reported_as_hardware_validation(self):
        freeze,decision,live=self.inputs();live['actual_gpu_test']='yes'
        with self.assertRaisesRegex(ValueError,'explicit boolean'):validate_online(freeze,decision,live)


if __name__=='__main__':unittest.main()

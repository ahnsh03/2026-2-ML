import copy
import unittest
from scripts.experiments.final_cycle_20261129.report import validate_assessment_gates


class ReportGateRecalculationTests(unittest.TestCase):
    def fixture(self):
        identity={'checkpoint_sha256':'same'}
        freeze=dict(perception_models={name:dict(perception_identity=identity.copy())for name in ['selected','parent_r2']},
            parent_review_name='parent',gates=dict(
                neural=dict(minimum_new_link_macro_iou_gain=.003,minimum_nonworse_link_fraction=2/3,
                    maximum_any_new_link_iou_drop=.03,supported_near_event_rate_max_increase=.01),
                review=dict(minimum_near_error_support=20,minimum_error_roads=2,
                    minimum_utility_recall_ratio_vs_random=1.25,minimum_near_error_road_macro_recall_gain_vs_random=.02),
                quality=dict(maximum_macro_mae_increase_vs_parent_pipeline=.01,minimum_interval90_macro_coverage=.8)),
            prior_runtime_retention=dict(reference_name='previous',maximum_supported_quality_macro_mae_increase=.01,
                maximum_utility_road_macro_recall_loss=.01,maximum_near_road_macro_recall_loss=.01))
        score=dict(marked_macro=.7,marked_by_segment={'a':.7,'b':.7},
            image_band_errors=dict(near=dict(supported_error_frame_rate=.2)))
        neural=dict(scores={name:copy.deepcopy(score)for name in ['selected','parent_r2']},
            selected_is_existing_parent=True,new_child_passes=False,failed_gates=[],marked_macro_gain=0.,marked_link_deltas={'a':0.,'b':0.})
        result=dict(review=dict(near_error_positives=40,near_error_positive_roads=2,utility_recall=.4,
            near_error_road_macro=.3,utility_road_macro=.4),random100_mean=dict(utility_recall=.1,near_error_road_macro=.1),
            supported_quality_macro_mae=.05,supported_interval90_macro_coverage=.9,
            review_gate=dict(passes=True,failed_gates=[]),quality_gate=dict(passes=True,failed_gates=[]))
        review=dict(results={name:copy.deepcopy(result)for name in ['primary','parent','previous']})
        return freeze,neural,review

    def test_consistent_frozen_metrics_pass(self):
        validate_assessment_gates(*self.fixture())

    def test_forged_review_success_is_rejected(self):
        f,n,r=self.fixture();r['results']['primary']['review']['utility_recall']=.1
        with self.assertRaisesRegex(ValueError,'assessment gate flags'):validate_assessment_gates(f,n,r)

    def test_low_coverage_cannot_keep_success_flag(self):
        f,n,r=self.fixture();r['results']['primary']['supported_interval90_macro_coverage']=.5
        with self.assertRaisesRegex(ValueError,'assessment gate flags'):validate_assessment_gates(f,n,r)

    def test_previous_runtime_retention_is_recomputed(self):
        f,n,r=self.fixture();r['results']['previous']['review']['utility_road_macro']=.7
        with self.assertRaisesRegex(ValueError,'assessment gate flags'):validate_assessment_gates(f,n,r)

    def test_retained_parent_cannot_claim_child_promotion(self):
        f,n,r=self.fixture();n['new_child_passes']=True
        with self.assertRaisesRegex(ValueError,'neural gate flags'):validate_assessment_gates(f,n,r)

    def test_changed_neural_identity_cannot_claim_parent_retention(self):
        f,n,r=self.fixture();f['perception_models']['selected']['perception_identity']['checkpoint_sha256']='other'
        with self.assertRaisesRegex(ValueError,'neural gate flags'):validate_assessment_gates(f,n,r)

    def test_integer_success_flags_are_rejected(self):
        f,n,r=self.fixture();r['results']['primary']['quality_gate']['passes']=1
        with self.assertRaisesRegex(ValueError,'assessment gate flags'):validate_assessment_gates(f,n,r)


if __name__=='__main__':unittest.main()

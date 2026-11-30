from copy import deepcopy
from quality_estimation.compact_policy_assessment import assess

GATES=dict(minimum_critical_rows=20,minimum_dark_normals=50,minimum_bright_normals=30,
    maximum_point_recall_drop=.03,maximum_budget_macro_recall_drop=.03,
    maximum_quality_MAE_increase=.01,minimum_dark_normal_absolute_reduction=.02,
    minimum_dark_normal_relative_reduction=.2,maximum_bright_normal_increase=.02,
    maximum_observed_FP_recall_drop=.05,similar_normal_rate_tolerance=.02,
    minimum_conditional_budget_macro_gain=.03,minimum_conditional_dark_absolute_reduction=.02,
    minimum_conditional_dark_relative_reduction=.2)


def metric(recall=.95,macro=.6,dark=.06,normal=.05):
    overall=dict(critical_rows=100,critical_recall=recall,normal_request_rate=normal,
        near_FP_rows=3,near_FP_recall=1.,offroad_FP_rows=0,offroad_FP_recall=None)
    return dict(pointwise=dict(overall=overall,dark_clock=dict(normal_rows=100,normal_request_rate=dark),
        bright_clock=dict(normal_rows=100,normal_request_rate=.04)),budget=dict(critical_road_macro_recall=macro))


def args():
    return [metric(),metric(.96,.58,.1,.07),metric(.94,.56,.12,.08),metric(.98,.6,.4,.25)]


def test_accepted_policy_reduces_night_requests_without_losing_error_retrieval():
    out=assess(*args(),GATES,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert out['accepted'];assert out['conditional_benefit']
    assert out['support_notes']


def test_silence_alone_cannot_pass():
    values=args();values[0]=metric(.1,.2,0,0)
    out=assess(*values,GATES,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert not out['accepted']
    assert 'pointwise_critical_retention'in out['failed_checks']
    assert 'matched_budget_macro_retention'in out['failed_checks']


def test_identical_common_reference_cannot_be_called_cluster_gain():
    values=args();values[2]=deepcopy(values[0])
    out=assess(*values,GATES,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert not out['accepted'];assert not out['conditional_benefit']


def test_small_observed_FP_loss_is_visible_even_if_aggregate_recall_passes():
    values=args();values[0]['pointwise']['overall']['near_FP_recall']=0
    out=assess(*values,GATES,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert not out['accepted'];assert 'near_FP_observed_retention'in out['failed_checks']


def test_support_and_predictor_accuracy_limits_are_checked():
    values=args();values[0]['pointwise']['overall']['critical_rows']=19
    out=assess(*values,GATES,quality=dict(candidate_MAE=.06,legacy_MAE=.04))
    assert not out['accepted'];assert 'critical_support'in out['failed_checks']
    assert 'whole_quality_MAE_retention'in out['failed_checks']


def test_fixed07_gain_cannot_hide_worse_actual_deployed_night_requests():
    values=args();values[0]['pointwise']['dark_clock']['normal_request_rate']=.11
    gates=dict(GATES,minimum_dark_normal_absolute_reduction_vs_legacy=.02,
               minimum_dark_normal_relative_reduction_vs_legacy=.2)
    out=assess(*values,gates,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert not out['accepted']
    assert out['checks']['dark_reduction_vs_same_support_07']
    assert not out['checks']['dark_reduction_vs_actual_legacy']


def test_road_macro_cannot_hide_lost_total_errors_under_a_fixed_budget():
    values=args()
    values[0]['budget']['overall']=dict(critical_recall=.1)
    values[1]['budget']['overall']=dict(critical_recall=.5)
    gates=dict(GATES,maximum_budget_overall_recall_drop=.03)
    out=assess(*values,gates,quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert not out['accepted']
    assert out['checks']['matched_budget_macro_retention']
    assert not out['checks']['matched_budget_overall_retention']


def test_explicit_common_only_question_does_not_claim_environment_benefit():
    values=args();values[2]=deepcopy(values[0])
    out=assess(*values,dict(GATES,require_conditional_advantage=False),
               quality=dict(candidate_MAE=.04,legacy_MAE=.04))
    assert out['accepted']
    assert not out['conditional_benefit']
    assert not out['conditional_advantage_required']

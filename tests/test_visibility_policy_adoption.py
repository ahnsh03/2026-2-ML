from copy import deepcopy
from scripts.experiments.visibility_cycle_20261130.assess_frozen_policy import judge


def gates():
    return dict(minimum_visible_critical_positives=20,minimum_night_review_normals=30,
        minimum_day_review_normals=30,minimum_intersection_review_normals=30,
        minimum_pointwise_critical_recall=.5,maximum_fixed_budget_recall_drop_over_legacy=.03,
        minimum_random_enrichment=1.5,maximum_night_normal_pointwise_false_request=.1,
        maximum_day_normal_pointwise_false_request=.1,maximum_raw_near_FP_recall_drop=.03,
        maximum_junction_normal_pointwise_false_request=.1,
        acceptance_paths=dict(A_better_budget_retrieval=dict(minimum_fixed_budget_critical_recall_gain=.03),
            B_fewer_normal_night_requests_with_noninferior_recall=dict(
                minimum_night_normal_FPR_absolute_reduction=.05,maximum_pointwise_critical_recall_drop=.03,
                maximum_day_normal_FPR_absolute_increase=.03,selected_pointwise_rows_must_not_increase=True)))


def metrics(budget=.4,point=.9,night=.2,selected=150):
    overall=dict(critical_errors=40,critical_recall=point,selected=selected,near_fp_recall=1.)
    p=dict(overall=overall,night=dict(review_normals=100,normal_false_request_rate=night),
           day=dict(review_normals=100,normal_false_request_rate=.08),
           junction=dict(review_normals=50,normal_false_request_rate=.08))
    b=dict(overall=dict(overall,critical_recall=budget))
    return dict(pointwise=p,fixed_budget=b,raw_pointwise=deepcopy(p),raw_fixed_budget=deepcopy(b))


def test_fewer_false_requests_cannot_pass_by_turning_recording_off():
    result=judge(metrics(budget=.4,point=0.,night=0.,selected=0),metrics(),.1,gates())
    assert not result['accepted']
    assert 'pointwise_critical_recall'in result['failed_gates']


def test_preserved_recall_and_lower_night_false_requests_can_pass_without_rank_gain():
    result=judge(metrics(budget=.4,point=.9,night=.07,selected=100),metrics(),.1,gates())
    assert result['accepted']
    assert result['acceptance_paths']==['B_fewer_normal_night_requests_with_noninferior_recall']


def test_better_ranking_does_not_excuse_losing_raw_near_false_positives():
    candidate=metrics(budget=.6,point=.9,night=.07,selected=100)
    candidate['raw_fixed_budget']['overall']['near_fp_recall']=.5
    result=judge(candidate,metrics(),.1,gates())
    assert not result['accepted']
    assert 'raw_fixed_budget_near_FP_retention'in result['failed_gates']


def test_three_percentage_point_boundary_is_not_rejected_by_binary_float_rounding():
    result=judge(metrics(budget=.43,point=.9,night=.07,selected=151),metrics(),.1,gates())
    assert result['accepted']
    assert result['acceptance_paths']==['A_better_budget_retrieval']


def test_good_average_day_and_night_rates_cannot_hide_junction_false_requests():
    candidate=metrics(budget=.6,point=.9,night=.07,selected=100)
    candidate['pointwise']['junction']['normal_false_request_rate']=.5
    result=judge(candidate,metrics(),.1,gates())
    assert not result['accepted']
    assert 'junction_normal_FPR'in result['failed_gates']


def test_junction_improvement_is_separate_when_night_rate_is_already_below_five_percent():
    rules=gates()
    rules['acceptance_paths']['C_fewer_junction_normal_requests_with_noninferior_recall']=dict(
        minimum_junction_normal_FPR_absolute_reduction=.1,maximum_pointwise_critical_recall_drop=.03,
        maximum_night_normal_FPR_absolute_increase=.03,maximum_day_normal_FPR_absolute_increase=.03,
        selected_pointwise_rows_must_not_increase=True)
    legacy=metrics(night=.04)
    legacy['pointwise']['junction']['normal_false_request_rate']=1.
    candidate=metrics(point=.9,night=.04,selected=100)
    result=judge(candidate,legacy,.1,rules)
    assert result['accepted']
    assert result['acceptance_paths']==['C_fewer_junction_normal_requests_with_noninferior_recall']
    candidate['raw_pointwise']['overall']['near_fp_recall']=.8
    assert not judge(candidate,legacy,.1,rules)['accepted']

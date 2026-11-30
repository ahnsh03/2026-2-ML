from copy import deepcopy
from quality_estimation.offline_review_assessment import judge_offline


def test_fixed_budget_success_never_certifies_a_live_trigger():
    def metrics(recall):
        part=dict(critical_errors=50,review_normals=100,critical_recall=recall,normal_false_request_rate=.03)
        return dict(fixed_budget={k:dict(part)for k in ['overall','night','day','junction']},
            raw_fixed_budget=dict(overall=dict(near_fp_recall=.7)))
    gates=dict(minimum_critical_positives=20,minimum_fixed_budget_recall_gain=.03,
        minimum_random_enrichment=1.5,maximum_raw_near_FP_fixed_budget_recall_drop=.03)
    for name in ['night','day','junction']:
        gates['minimum_'+name+'_normals']=30
        gates['maximum_'+name+'_normal_fixed_budget_request']=.1
    candidate=metrics(.4);legacy=metrics(.3)
    # A catastrophically bad live trigger cannot become certified here.
    candidate['pointwise']=dict(normal_false_request_rate=1.)
    result=judge_offline(candidate,legacy,.1,gates)
    assert result['accepted']and not result['online_trigger_eligibility_assessed']
    bad=deepcopy(candidate);bad['fixed_budget']['junction']['normal_false_request_rate']=.11
    assert not judge_offline(bad,legacy,.1,gates)['accepted']

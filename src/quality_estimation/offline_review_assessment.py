"""Judge fixed-budget selection independently from live-trigger eligibility."""
import numpy as np

EPS=1e-12


def judge_offline(candidate,legacy,random_recall,gates):
    b=candidate['fixed_budget'];old=legacy['fixed_budget'];failed=[]
    metrics=[b['overall']['critical_recall'],old['overall']['critical_recall'],
             *[b[k]['normal_false_request_rate']for k in ['night','day','junction']]]
    if any(v is None or not np.isfinite(v)for v in metrics):
        return dict(accepted=False,failed_gates=['undefined_required_metric'])
    gain=metrics[0]-metrics[1]
    checks=[(b['overall']['critical_errors']>=gates['minimum_critical_positives'],'critical_support'),
        (gain+EPS>=gates['minimum_fixed_budget_recall_gain'],'fixed_budget_gain'),
        (b['overall']['critical_recall']+EPS>=random_recall*gates['minimum_random_enrichment'],'random_enrichment')]
    for name in ['night','day','junction']:
        checks.extend([
            (b[name]['review_normals']>=gates['minimum_'+name+'_normals'],name+'_normal_support'),
            (b[name]['normal_false_request_rate']<=gates['maximum_'+name+'_normal_fixed_budget_request']+EPS,
             name+'_fixed_budget_normal_requests')])
    after=candidate['raw_fixed_budget']['overall']['near_fp_recall']
    before=legacy['raw_fixed_budget']['overall']['near_fp_recall']
    if after is not None and before is not None:
        checks.append((after+EPS>=before-gates['maximum_raw_near_FP_fixed_budget_recall_drop'],
                       'raw_near_FP_fixed_budget_retention'))
    failed=[name for passed,name in checks if not passed]
    return dict(accepted=not failed,failed_gates=failed,fixed_budget_recall_gain=gain,
        random_enrichment=metrics[0]/random_recall if random_recall>0 else None,
        online_trigger_eligibility_assessed=False)


def offline_conditional_benefit(primary,common,criteria):
    a=primary['fixed_budget'];b=common['fixed_budget']
    values=[a['overall']['critical_recall'],b['overall']['critical_recall'],
            a['night']['normal_false_request_rate'],b['night']['normal_false_request_rate']]
    if any(v is None for v in values):return False
    gain=values[0]-values[1]
    return (gain+EPS>=criteria['minimum_fixed_budget_recall_gain']or
        (values[3]-values[2]+EPS>=criteria['minimum_night_normal_fixed_budget_request_reduction']
         and gain+EPS>=-criteria['maximum_fixed_budget_recall_drop']))

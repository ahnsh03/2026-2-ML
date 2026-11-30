"""Predeclared pointwise/matched-budget evidence checks for compact IoU gates."""
import math


def assess(candidate,legacy,common,fixed07,gates,*,quality):
    """A quiet policy cannot pass by missing errors or by matching a global gate."""
    cp,lp,gp,fp=[r['pointwise']for r in [candidate,legacy,common,fixed07]]
    cb,lb,gb=[r['budget']for r in [candidate,legacy,common]]
    checks={};notes=[];eps=1e-12
    def finite(x):return x is not None and math.isfinite(float(x))
    required=[cp['overall']['critical_recall'],lp['overall']['critical_recall'],
        gp['overall']['critical_recall'],cb['critical_road_macro_recall'],
        lb['critical_road_macro_recall'],gb['critical_road_macro_recall'],
        cp['dark_clock']['normal_request_rate'],gp['dark_clock']['normal_request_rate'],
        fp['dark_clock']['normal_request_rate'],cp['bright_clock']['normal_request_rate'],
        fp['bright_clock']['normal_request_rate'],cp['overall']['normal_request_rate'],
        gp['overall']['normal_request_rate'],quality['candidate_MAE'],quality['legacy_MAE']]
    if not all(finite(x)for x in required):
        return dict(accepted=False,failed_checks=['undefined_required_metric'],checks={},conditional_benefit=False)
    checks['critical_support']=cp['overall']['critical_rows']>=gates['minimum_critical_rows']
    checks['dark_normal_support']=cp['dark_clock']['normal_rows']>=gates['minimum_dark_normals']
    checks['bright_normal_support']=cp['bright_clock']['normal_rows']>=gates['minimum_bright_normals']
    checks['pointwise_critical_retention']=cp['overall']['critical_recall']+eps>=lp['overall']['critical_recall']-gates['maximum_point_recall_drop']
    checks['matched_budget_macro_retention']=cb['critical_road_macro_recall']+eps>=lb['critical_road_macro_recall']-gates['maximum_budget_macro_recall_drop']
    checks['whole_quality_MAE_retention']=quality['candidate_MAE']<=quality['legacy_MAE']+gates['maximum_quality_MAE_increase']+eps
    before=fp['dark_clock']['normal_request_rate'];after=cp['dark_clock']['normal_request_rate']
    reduction=before-after;relative=reduction/before if before>0 else None
    checks['dark_reduction_vs_same_support_07']=(reduction+eps>=gates['minimum_dark_normal_absolute_reduction']
        and relative is not None and relative+eps>=gates['minimum_dark_normal_relative_reduction'])
    checks['bright_normals_not_worse']=cp['bright_clock']['normal_request_rate']<=fp['bright_clock']['normal_request_rate']+gates['maximum_bright_normal_increase']+eps
    legacy_dark=lp['dark_clock'].get('normal_request_rate')
    legacy_dark_gain=legacy_dark-after if finite(legacy_dark) else None
    if 'minimum_dark_normal_absolute_reduction_vs_legacy' in gates:
        checks['dark_reduction_vs_actual_legacy']=(finite(legacy_dark_gain) and legacy_dark>0
            and legacy_dark_gain+eps>=gates['minimum_dark_normal_absolute_reduction_vs_legacy']
            and legacy_dark_gain/legacy_dark+eps>=gates['minimum_dark_normal_relative_reduction_vs_legacy'])
    if 'maximum_bright_normal_increase_vs_legacy' in gates:
        old_bright=lp['bright_clock'].get('normal_request_rate')
        checks['bright_retention_vs_actual_legacy']=(finite(old_bright)
            and cp['bright_clock']['normal_request_rate']<=old_bright+gates['maximum_bright_normal_increase_vs_legacy']+eps)
    if 'maximum_budget_overall_recall_drop' in gates:
        current_budget=cb.get('overall',{}).get('critical_recall')
        old_budget=lb.get('overall',{}).get('critical_recall')
        checks['matched_budget_overall_retention']=(finite(current_budget) and finite(old_budget)
            and current_budget+eps>=old_budget-gates['maximum_budget_overall_recall_drop'])
    for kind in ['near_FP','offroad_FP']:
        n=cp['overall'][kind+'_rows'];after=cp['overall'][kind+'_recall'];before_type=lp['overall'][kind+'_recall']
        if n and finite(after)and finite(before_type):
            checks[kind+'_observed_retention']=after+eps>=before_type-gates['maximum_observed_FP_recall_drop']
            if n<20:notes.append(kind+' has fewer than20 frames; population-level FP retention is not established')
        else:notes.append(kind+' has no observed positive support')
    budget_gain=cb['critical_road_macro_recall']-gb['critical_road_macro_recall']
    common_dark=gp['dark_clock']['normal_request_rate'];dark_gain=common_dark-cp['dark_clock']['normal_request_rate']
    common_relative=dark_gain/common_dark if common_dark>0 else None
    similar_normals=cp['overall']['normal_request_rate']<=gp['overall']['normal_request_rate']+gates['similar_normal_rate_tolerance']+eps
    better_retrieval=(budget_gain+eps>=gates['minimum_conditional_budget_macro_gain']and similar_normals
        and cp['overall']['critical_recall']+eps>=gp['overall']['critical_recall']-gates['maximum_point_recall_drop'])
    fewer_normal=(dark_gain+eps>=gates['minimum_conditional_dark_absolute_reduction']
        and common_relative is not None and common_relative+eps>=gates['minimum_conditional_dark_relative_reduction']
        and cp['overall']['critical_recall']+eps>=gp['overall']['critical_recall']-gates['maximum_point_recall_drop']
        and cb['critical_road_macro_recall']+eps>=gb['critical_road_macro_recall']-gates['maximum_budget_macro_recall_drop'])
    checks['conditional_advantage_over_common']=better_retrieval or fewer_normal
    require_conditional=gates.get('require_conditional_advantage',True)
    failed=[name for name,value in checks.items()if not value
            and (name!='conditional_advantage_over_common' or require_conditional)]
    return dict(accepted=not failed,failed_checks=failed,checks=checks,
        conditional_benefit=checks['conditional_advantage_over_common'],
        conditional_advantage_required=require_conditional,
        conditional_paths=[name for name,ok in [('better_retrieval',better_retrieval),('fewer_dark_normal_requests',fewer_normal)]if ok],
        dark_normal_absolute_reduction_vs_07=reduction,dark_normal_relative_reduction_vs_07=relative,
        macro_budget_gain_over_common=budget_gain,dark_normal_absolute_gain_over_common=dark_gain,
        dark_normal_absolute_reduction_vs_actual_legacy=legacy_dark_gain,
        support_notes=notes,scope='Predeclared descriptive gates on dependent simulator frames; not a safety or physical-visibility guarantee')

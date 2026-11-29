"""Choose a matched GP common/conditional pair on new Dev, before confirmation."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import sys
from common.bridge import sha256_file

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.experiments.visibility_cycle_20261130.assess_frozen_policy import judge


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['comparison','protocol','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve development choices')
    report=json.loads((a.comparison/'summary.json').read_text())
    policies=json.loads((a.comparison/'policies.json').read_text())
    if report['policies_sha256']!=sha256_file(a.comparison/'policies.json'):
        raise ValueError('comparison policies changed')
    protocol=json.loads(a.protocol.read_text());dev=report['results']['development']
    random=report['random']['development']['critical_recall_mean'];rows={r['name']:r for r in report['summary_rows']}
    decisions={};regressions={}
    for name in policies:
        decisions[name]=judge(dev[name],dev['legacy_op2'],random,protocol['confirmation_gates'])
        reasons=[]
        for role in ['old_development','opened_confirmation']:
            old=report['results'][role];before=old['legacy_op2'];after=old[name]
            b=before['fixed_budget']['overall']['critical_recall'];v=after['fixed_budget']['overall']['critical_recall']
            if b is not None and v is not None and v+1e-12<b-.1:reasons.append(role+'_budget_recall_drop_over10pp')
            for subset in ['night','day']:
                b=before['pointwise'][subset]['normal_false_request_rate'];v=after['pointwise'][subset]['normal_false_request_rate']
                if b is not None and v is not None and v>b+.1+1e-12:reasons.append(role+'_'+subset+'_normal_FPR_increase_over10pp')
        regressions[name]=reasons
    def feasible(name):return decisions[name]['accepted']and not regressions[name]
    def rank(name):
        r=rows[name];model=r['model']
        return (-r['budget_recall'],r['night_FPR'],max(r['night_FPR'],r['day_FPR'],r['junction_FPR']),
            -r['point_recall'],0 if model=='legacy_GP_control'else 1 if model.endswith('original_recipe')else 2,
            r['far_weight'],r['near_guard'],name)
    # Global gates are independent of RGB context assignments. Rank one exact
    # copy per model/weight/guard; later match the conditional environment.
    global_names=[name for name,r in rows.items()if r['grouping']=='global'and r['environment']=='legacy_photo12_k16']
    feasible_globals=sorted([name for name in global_names if feasible(name)],key=rank)
    feasible_all=sorted([name for name in rows if feasible(name)],key=rank)
    primary=None;global_name=None;selected_global=None;conditional_feasible=None
    if feasible_globals:
        selected_global=feasible_globals[0];base=rows[selected_global]
        matched=[name for name,r in rows.items()if r['grouping']!='global'and
                 (r['model'],r['far_weight'],r['near_guard'])==(base['model'],base['far_weight'],base['near_guard'])]
        feasible_conditional=sorted([name for name in matched if feasible(name)],key=rank)
        if feasible_conditional:
            primary=feasible_conditional[0];conditional_feasible=True
        else:
            # The common gate is the validated Dev choice. Keep the best
            # matched conditional hypothesis as a prospective test, never an
            # automatic release; the frozen global fallback still must pass.
            primary=sorted(matched,key=lambda n:(len(decisions[n]['failed_gates'])+len(regressions[n]),rank(n)))[0]
            conditional_feasible=False
        r=rows[primary]
        global_name=next(name for name,v in rows.items()if v['grouping']=='global'and
            (v['model'],v['environment'],v['far_weight'],v['near_guard'])==
            (r['model'],r['environment'],r['far_weight'],r['near_guard']))
        # This comparison isolates thresholds, not a different GP/context fit.
        if dev[global_name]!=dev[selected_global]:raise ValueError('global control unexpectedly depends on its RGB cluster mapping')
    elif feasible_all:
        primary=feasible_all[0];conditional_feasible=rows[primary]['grouping']!='global'
        r=rows[primary]
        if r['grouping']!='global':global_name=next(name for name,v in rows.items()if v['grouping']=='global'and
            (v['model'],v['environment'],v['far_weight'],v['near_guard'])==
            (r['model'],r['environment'],r['far_weight'],r['near_guard']))
    result=dict(version='visibility-Dev-policy-choice-1',chosen_utc=datetime.now(timezone.utc).isoformat(),
        primary_policy=primary,same_GP_global_policy=global_name,
        best_Dev_common_policy=selected_global,conditional_passed_Dev_gates=conditional_feasible,
        feasible_common_policies=len(feasible_globals),feasible_all_policies=len(feasible_all),
        primary_metrics=dev[primary]if primary else None,global_metrics=dev[global_name]if global_name else None,
        primary_decision=decisions[primary]if primary else None,
        global_decision=decisions[global_name]if global_name else None,
        all_decisions=decisions,severe_regression_diagnostics=regressions,
        selection='New Dev gate-feasible common model/weight/guard first; fixed-budget recall, night FPR, worst subgroup FPR, point recall, simplicity. Then a matched conditional hypothesis, with an identical-GP/context common fallback. Old opened data only reject >10pp severe recall/FPR regressions.',
        fresh_confirmation_accessed=False,source_summary_sha256=sha256_file(a.comparison/'summary.json'),
        source_protocol_sha256=sha256_file(a.protocol),source_sha256=sha256_file(Path(__file__)))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k]for k in ['primary_policy','same_GP_global_policy','feasible_common_policies','feasible_all_policies','conditional_passed_Dev_gates']},indent=2),flush=True)


if __name__=='__main__':main()

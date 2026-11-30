"""Choose a fixed-budget hypothesis without certifying a live recording trigger."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json
from common.bridge import sha256_file
from quality_estimation.offline_review_assessment import judge_offline


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['comparison','protocol','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve offline development choices')
    report=json.loads((a.comparison/'summary.json').read_text())
    policies=json.loads((a.comparison/'policies.json').read_text())
    protocol=json.loads(a.protocol.read_text())
    if report['policies_sha256']!=sha256_file(a.comparison/'policies.json'):raise ValueError('policies changed')
    dev=report['results']['development'];rows={r['name']:r for r in report['summary_rows']}
    random=report['random']['development']['critical_recall_mean']
    decisions={name:judge_offline(dev[name],dev['legacy_op2'],random,protocol['offline_gates'])for name in rows}
    regression={}
    for name in rows:
        reasons=[]
        for role in ['old_development','opened_confirmation']:
            before=report['results'][role]['legacy_op2']['fixed_budget']['overall']['critical_recall']
            after=report['results'][role][name]['fixed_budget']['overall']['critical_recall']
            if before is not None and after is not None and after+1e-12<before-.1:
                reasons.append(role+'_budget_recall_drop_over10pp')
        regression[name]=reasons
    def feasible(name):return decisions[name]['accepted']and not regression[name]
    def rank(name):
        r=rows[name];b=dev[name]['fixed_budget']
        columns=len(report['models'][r['model']].get('feature_columns',[]))
        return (-b['overall']['critical_recall'],
            max(b[k]['normal_false_request_rate']for k in ['night','day','junction']),
            b['night']['normal_false_request_rate'],columns,r['far_weight'],r['near_guard'],name)
    common=sorted([name for name,r in rows.items()if r['grouping']=='global'
        and r['environment']=='legacy_photo12_k16'and feasible(name)],key=rank)
    all_feasible=sorted([name for name in rows if feasible(name)],key=rank)
    primary=None;global_name=None;conditional_feasible=None
    if common:
        base=rows[common[0]]
        matched=[name for name,r in rows.items()if r['grouping']!='global'and
            (r['model'],r['far_weight'],r['near_guard'])==(base['model'],base['far_weight'],base['near_guard'])]
        passed=sorted([n for n in matched if feasible(n)],key=rank)
        primary=passed[0]if passed else min(matched,key=lambda n:(len(decisions[n]['failed_gates'])+len(regression[n]),rank(n)))
        conditional_feasible=bool(passed)
    elif all_feasible:
        primary=all_feasible[0];conditional_feasible=rows[primary]['grouping']!='global'
    if primary and rows[primary]['grouping']!='global':
        r=rows[primary]
        global_name=next(n for n,v in rows.items()if v['grouping']=='global'and
            (v['model'],v['environment'],v['far_weight'],v['near_guard'])==
            (r['model'],r['environment'],r['far_weight'],r['near_guard']))
    result=dict(version='offline-Dev-policy-choice-1',chosen_utc=datetime.now(timezone.utc).isoformat(),
        candidate_use='offline_only',primary_policy=primary,same_GP_global_policy=global_name,
        feasible_common_policies=len(common),feasible_all_policies=len(all_feasible),
        conditional_passed_Dev_gates=conditional_feasible,all_decisions=decisions,
        severe_regression_diagnostics=regression,source_summary_sha256=sha256_file(a.comparison/'summary.json'),
        source_protocol_sha256=sha256_file(a.protocol),source_sha256=sha256_file(Path(__file__)),
        selection='Offline budget gates only; prefer a feasible common model and matched conditional hypothesis; freeze both before new confirmation. Never updates online eligibility.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k]for k in ['primary_policy','same_GP_global_policy','feasible_common_policies','feasible_all_policies']}))


if __name__=='__main__':main()

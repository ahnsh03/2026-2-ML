"""Assess the sealed Dev choice and all matched controls, without reselection."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json

from common.bridge import sha256_file
from quality_estimation.condition_evaluation import condition_metrics
from quality_estimation.downstream_adoption import judge, contrast
from scripts.experiments.gp_event_20261130.choose_latest_perception import load, paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['study', 'choice', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the original prospective assessment')
    read = lambda path: json.loads(path.read_text())
    chosen = read(a.choice)
    gatepath = a.study / 'protocol/downstream_gates_v1.json'
    gates = read(gatepath)
    if sha256_file(gatepath) != chosen['gates_sha256']:
        raise ValueError('prospective adoption gates changed')
    seal = read(a.study / 'protocol/confirmation_outcome_opening_v1.json')
    if seal['choice_sha256'] != sha256_file(a.choice):
        raise ValueError('Dev choice was not sealed before opening outcomes')
    parent = load(a.study / 'confirmation/evaluations/parent')
    bm = condition_metrics(parent[1], hours=gates['confirmation_hours'])
    records, samples = [], {}
    step = chosen['common_step']
    source = {r['arm']:r for r in chosen['candidates'] if r['step']==step}
    if len(source) != 7:
        raise ValueError('seven matched controls required')
    for arm, development in source.items():
        evaluation = load(a.study / 'confirmation/evaluations' / arm)
        paired(parent, evaluation)
        if evaluation[0]['perception_identity'] != development['perception_identity']:
            raise ValueError('prospective weights differ from sealed development choice')
        cm = condition_metrics(evaluation[1], hours=gates['confirmation_hours'])
        record = dict(arm=arm, step=step, perception_identity=development['perception_identity'],
            condition=cm, comparison_with_parent=contrast(parent[1],evaluation[1],gates,hours=gates['confirmation_hours']),
            decision=judge(bm,cm,chosen['parent']['legacy_retention'],development['legacy_retention'],gates),
            summary_sha256=sha256_file(a.study/'confirmation/evaluations'/arm/'summary.json'))
        records.append(record)
        samples[arm] = evaluation[1]
    pairs = [('ReplayOnlyCumulative', x) for x in source if x != 'ReplayOnlyCumulative']
    pairs += [('UniformRandom', x) for x in source if x not in ['UniformRandom', 'ReplayOnlyCumulative']]
    pairs += [('CommonIoU','ClusterIoU'),('RGBBalancedRandom','RGBBalancedRisk')]
    contrasts = {f'{before}__to__{after}':contrast(samples[before],samples[after],gates,
                 hours=gates['confirmation_hours']) for before,after in pairs}
    fixed_arm = chosen['selected']['arm']
    fixed = next((r for r in records if r['arm']==fixed_arm), None)
    eligible = fixed is not None and fixed['decision']['passes']
    result = dict(version='downstream-prospective-assessment-1',
        created_utc=datetime.now(timezone.utc).isoformat(), common_step=step,
        Dev_selected_arm=fixed_arm, selected_perception_identity=chosen['selected']['perception_identity'],
        selected_NN_passes_confirmation=eligible, confirmation_did_not_reselect=True,
        parent_condition=bm, candidates=records, matched_contrasts=contrasts,
        deployment_authorized=False,
        deployment_reason='Separate version-matched GP/error/calibration and native runtime checks are required even after perception gates pass.',
        choice_sha256=sha256_file(a.choice), outcome_opening_sha256=sha256_file(a.study/'protocol/confirmation_outcome_opening_v1.json'),
        source_sha256=sha256_file(Path(__file__)),
        scope='One optimizer seed, three sites in the same simulator map. Weather/hour cells equally weighted; '
              'raw GT IoU does not label human-visible safety failures. All other arms are matched diagnostic controls, '
              'not replacement candidates chosen after test outcomes. Selection benefit is distinct from NN adoption.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(selected=fixed_arm,passes_confirmation=eligible,
        failed_gates=fixed['decision']['failed_gates'] if fixed else ['no_Dev_adoption'])),flush=True)


if __name__=='__main__':
    main()

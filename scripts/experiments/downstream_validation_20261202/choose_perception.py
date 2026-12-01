"""Seal a matched-budget Dev choice before opening prospective NN outcomes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json

from common.bridge import sha256_file
from quality_estimation.condition_evaluation import condition_metrics
from quality_estimation.downstream_adoption import judge, common_checkpoint, choose, contrast
from quality_estimation.perception_identity import identity_from_adaptation
from scripts.experiments.gp_event_20261130.choose_latest_perception import load, paired, retention_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['study', 'parent-run', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the original Dev choice')
    read = lambda path: json.loads(path.read_text())
    gpath = a.study / 'protocol/downstream_gates_v1.json'
    gates = read(gpath)
    complete = a.study / 'reports/main_training_complete_v1.json'
    finished = read(complete)['completed']
    expected = read(a.study / 'protocol/main_training_freeze_v1.json')['order']
    if [r['arm'] for r in finished] != expected:
        raise ValueError('all frozen matched arms must finish')
    base = load(a.study / 'runs/parent/development_JPEG90')
    old = load(a.study / 'runs/parent/legacy_retention')
    bm = condition_metrics(base[1], hours=gates['development_hours'])
    br = retention_metrics(old)
    records, samples = [], {}
    for arm in finished:
        for item in arm['candidates']:
            run = Path(item['run'])
            dev, legacy = load(run / 'development_JPEG90'), load(run / 'legacy_retention')
            paired(base, dev)
            paired(old, legacy)
            identity = identity_from_adaptation(run)
            if any(e[0]['perception_identity'] != identity for e in [dev, legacy]):
                raise ValueError('evaluation checkpoint mismatch')
            cm, cr = condition_metrics(dev[1], hours=gates['development_hours']), retention_metrics(legacy)
            record = dict(arm=arm['arm'], step=item['step'], run=str(run), perception_identity=identity,
                          condition=cm, legacy_retention=cr, decision=judge(bm, cm, br, cr, gates),
                          Dev_summary_sha256=sha256_file(run / 'development_JPEG90/summary.json'),
                          retention_summary_sha256=sha256_file(run / 'legacy_retention/summary.json'))
            records.append(record)
            samples[(arm['arm'], item['step'])] = dev[1]
    step, means = common_checkpoint(records, expected)
    winner = choose(records, step)
    selected = winner if winner else dict(arm='Retain_r3', step=0, run=str(a.parent_run),
        perception_identity=identity_from_adaptation(a.parent_run), condition=bm, legacy_retention=br)
    pairs = [('ReplayOnlyCumulative', x) for x in expected if x != 'ReplayOnlyCumulative']
    pairs += [('UniformRandom', x) for x in expected if x not in ['UniformRandom', 'ReplayOnlyCumulative']]
    pairs += [('CommonIoU', 'ClusterIoU'), ('RGBBalancedRandom', 'RGBBalancedRisk')]
    contrasts = {f'{before}__to__{after}': contrast(samples[(before,step)], samples[(after,step)],
                 gates, hours=gates['development_hours']) for before, after in pairs}
    out = dict(version='downstream-Dev-choice-1', created_utc=datetime.now(timezone.utc).isoformat(),
        common_step=step, step_averaged_Dev_macro=means, selected=selected, candidates=records,
        parent=dict(condition=bm, legacy_retention=br), Dev_contrasts=contrasts,
        fresh_confirmation_outcomes_accessed=False, all_arms_completed=True,
        gates_sha256=sha256_file(gpath), completion_sha256=sha256_file(complete),
        source_sha256=sha256_file(Path(__file__)),
        scope='Dev-selected NN only. Confirm selected NN once without choosing a replacement after fresh outcomes. '
              'Dev contrasts are descriptive after checkpoint selection; downstream selection claims require fresh matched comparisons.')
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(selected=selected['arm'], common_step=step,
        macro=selected['condition']['primary_condition_macro_IoU'])), flush=True)


if __name__ == '__main__':
    main()

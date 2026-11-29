"""Choose declared neural snapshots using reopened latest Dev and retention.

The old confirmation population is explicitly development data in this cycle.
This decision must precede collection and opening of the new confirmation.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json

import numpy as np

from common.bridge import sha256_file
from quality_estimation.evidence_metrics import verify_paired_ids
from quality_estimation.perception_identity import identity_from_adaptation
from quality_estimation.review_targets import support_aware_targets


def read(path):
    return json.loads(Path(path).read_text())


def load(directory):
    summary = read(directory / 'summary.json')
    if (directory / '_SUCCESS').read_text().strip() != sha256_file(directory / 'summary.json'):
        raise ValueError('evaluation is not complete')
    rows = [json.loads(line) for line in (directory / 'per_frame.jsonl').read_text().splitlines()]
    if len(rows) != summary['rows']:
        raise ValueError('evaluation count differs')
    return summary, rows


def paired(base, candidate):
    a, left = base
    b, right = candidate
    for name in ['manifest_sha256', 'device', 'precision']:
        if a[name] != b[name]:
            raise ValueError('unmatched evaluation: ' + name)
    verify_paired_ids([r['sample_id'] for r in left], [r['sample_id'] for r in right])
    for r, s in zip(left, right):
        for head in ['lane', 'drivable', 'white', 'yellow', 'stopline']:
            if r['counts'][head][0] + r['counts'][head][2] != s['counts'][head][0] + s['counts'][head][2]:
                raise ValueError('GT support changed across neural candidates')


def latest_metrics(evaluation):
    summary, rows = evaluation
    counts = np.asarray([r['region_counts'] for r in rows], np.int64)
    return dict(
        supported_road_macro_iou=summary['metrics']['lane']['supported_macro_road_iou'],
        supported_by_road=summary['metrics']['lane']['supported_by_road'],
        near_supported_error_rate=float(support_aware_targets(counts)['near']['error'].mean()),
        rows=len(rows),
    )


def retention_metrics(evaluation):
    _, rows = evaluation
    part = [r for r in rows if r['adaptation_role'] == 'retention']
    if not part:
        raise ValueError('original retention set is missing')
    def pooled_head(part, name):
        c = np.asarray([r['counts'][name] for r in part], np.int64).sum(0)
        return float(c[0] / c.sum()) if c.sum() else None
    pooled = {}
    for name in ['lane', 'drivable', 'white', 'yellow', 'stopline']:
        c = np.asarray([r['counts'][name] for r in part], np.int64).sum(0)
        pooled[name] = float(c[0] / c.sum()) if c.sum() else None
    front = [r for r in part if r['view'] == 'front' and r.get('region_counts') is not None]
    return dict(pooled_pixel_iou=pooled, rows=len(part),
        by_view={view: {head: pooled_head([r for r in part if r['view']==view],head)
            for head in ['lane','drivable']} for view in sorted({r['view']for r in part})},
        near_supported_error_rate=float(support_aware_targets(np.asarray([r['region_counts']for r in front]))['near']['error'].mean())if front else None)


def judge(base, candidate, base_retention, retention, gates):
    failures = []
    gain = candidate['supported_road_macro_iou'] - base['supported_road_macro_iou']
    deltas = {road: candidate['supported_by_road'][road] - value
              for road, value in base['supported_by_road'].items()}
    fraction = sum(value >= 0 for value in deltas.values()) / len(deltas)
    if gain < gates['minimum_supported_road_macro_iou_gain']:
        failures.append('latest_macro_minimum_gain')
    if fraction < gates['minimum_nonworse_supported_road_fraction']:
        failures.append('nonworse_road_fraction')
    if min(deltas.values()) < -gates['maximum_any_supported_road_iou_drop']:
        failures.append('worst_road_loss')
    if candidate['near_supported_error_rate'] > base['near_supported_error_rate'] + gates['maximum_near_supported_event_rate_increase']:
        failures.append('near_supported_error_increase')
    for head in ['lane', 'drivable']:
        before = base_retention['pooled_pixel_iou'][head]
        after = retention['pooled_pixel_iou'][head]
        limit = gates['original_pooled_' + head + '_iou_max_drop']
        if before is not None and (after is None or after < before - limit):
            failures.append('original_retention_' + head)
    if 'original_pooled_marking_class_iou_max_drop' in gates:
        for head in ['white','yellow','stopline']:
            before=base_retention['pooled_pixel_iou'][head];after=retention['pooled_pixel_iou'][head]
            if before is not None and(after is None or after<before-gates['original_pooled_marking_class_iou_max_drop']):
                failures.append('original_retention_'+head)
    if 'original_per_view_lane_drivable_iou_max_drop' in gates:
        for view,heads in base_retention['by_view'].items():
            for head,before in heads.items():
                after=retention['by_view'][view][head]
                if before is not None and(after is None or after<before-gates['original_per_view_lane_drivable_iou_max_drop']):
                    failures.append('original_retention_'+view+'_'+head)
    if 'original_near_supported_event_rate_max_increase' in gates:
        before=base_retention['near_supported_error_rate'];after=retention['near_supported_error_rate']
        if before is not None and(after is None or after>before+gates['original_near_supported_event_rate_max_increase']):
            failures.append('original_retention_near_supported_error_increase')
    return dict(passes=not failures, failed_gates=failures, latest_macro_gain=gain,
                road_deltas=deltas, nonworse_road_fraction=fraction)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['study', 'parent-run', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the recorded development choice')
    study = a.study
    gates = read(study / 'protocol/neural_development_gates.json')
    base = load(study / 'runs/parent_latest')
    old = load(study / 'runs/parent_legacy')
    bm, br = latest_metrics(base), retention_metrics(old)
    complete = read(study / 'reports/long_adaptation_complete.json')
    records = []
    for arm in complete['records']:
        for item in arm['candidates']:
            run = Path(item['run'])
            latest, legacy = load(run / 'eval_latest'), load(run / 'eval_legacy')
            paired(base, latest)
            paired(old, legacy)
            identity = identity_from_adaptation(run)
            if latest[0]['perception_identity'] != identity or legacy[0]['perception_identity'] != identity:
                raise ValueError('evaluation does not belong to the declared checkpoint')
            cm, cr = latest_metrics(latest), retention_metrics(legacy)
            records.append(dict(arm=arm['arm'], step=item['step'], run=str(run),
                source_execution=arm['source_execution'], perception_identity=identity,
                latest=cm, original_retention=cr, **judge(bm, cm, br, cr, gates),
                latest_evaluation_sha256=sha256_file(run / 'eval_latest/summary.json'),
                retention_evaluation_sha256=sha256_file(run / 'eval_legacy/summary.json')))
    eligible = [r for r in records if r['passes']]
    selected = max(eligible, key=lambda r: (r['latest']['supported_road_macro_iou'],
        -r['latest']['near_supported_error_rate'], -r['step'])) if eligible else dict(
        arm='Retain_r2', step=0, run=str(a.parent_run), perception_identity=identity_from_adaptation(a.parent_run),
        latest=bm, original_retention=br)
    result = dict(version='GP-event-latest-neural-choice-1', created_utc=datetime.now(timezone.utc).isoformat(),
        selected=selected, candidates=records, parent=dict(latest=bm, original_retention=br),
        selection_uses_latest_development=True, old_confirmation_is_now_development=True,
        new_confirmation_accessed=False, GT_environment_arm_is_an_oracle_intervention=True,
        gates_sha256=sha256_file(study / 'protocol/neural_development_gates.json'),
        completion_sha256=sha256_file(study / 'reports/long_adaptation_complete.json'),
        source_sha256=sha256_file(Path(__file__)),
        scope='Neural Dev choice only. GP-vs-random selection effects require matched arms; objective and checkpoint selection gains are separate. Fresh confirmation cannot choose another winner.')
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(selected=selected['arm'], step=selected['step'], latest=selected['latest'])), flush=True)


if __name__ == '__main__':
    main()

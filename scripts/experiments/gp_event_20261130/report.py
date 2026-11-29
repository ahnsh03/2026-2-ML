"""Export aggregate GP-cycle evidence, preserving original and public hashes.

This report does not rerank models or reinterpret a failed adoption as a pass.
Dataset rows, selected IDs and external filesystem locations are excluded.
"""
from pathlib import Path
import argparse
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common.bridge import sha256_file
from scripts.experiments.gp_event_20261130.decide_adoption import choose, validate


def read(path):
    return json.loads(Path(path).read_text())


def verify_neural_numbers(freeze, result):
    """Reject a success flag inconsistent with the frozen numerical criteria."""
    gate = freeze['gates']['neural']
    before, after = result['parent'], result['selected']
    support = result['supported_rows_by_road']
    if not support:
        raise ValueError('missing planned-road support')
    delta = {road: after['supported_by_road'][road] - value
             for road, value in before['supported_by_road'].items()}
    gain = after['supported_road_macro_iou'] - before['supported_road_macro_iou']
    fraction = sum(v >= 0 for v in delta.values()) / len(support)
    failures = []
    if gain < gate['minimum_supported_road_macro_iou_gain']:
        failures.append('fresh_minimum_road_macro_iou_gain')
    if fraction < gate['minimum_nonworse_supported_road_fraction']:
        failures.append('fresh_nonworse_road_fraction')
    if not delta or min(delta.values()) < -gate['maximum_any_supported_road_iou_drop']:
        failures.append('fresh_worst_road_loss')
    if after['near_supported_error_rate'] > before['near_supported_error_rate'] + gate['maximum_near_supported_event_rate_increase']:
        failures.append('fresh_near_supported_error_increase')
    if any(v < gate['minimum_whole_quality_supported_rows_per_road'] for v in support.values()):
        failures.append('fresh_supported_quality_rows_per_road')
    if freeze['perception_models']['selected']['perception_identity'] == freeze['perception_models']['parent_r2']['perception_identity']:
        failures.append('no_new_neural_checkpoint')
    expected = dict(passes=not failures, failed_gates=failures, road_macro_iou_gain=gain,
                    by_road_iou_gain=delta, nonworse_road_fraction=fraction)
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError('neural report disagrees with its frozen numerical gates')


def aggregates(value):
    """Remove row memberships and local locations; never alter numeric results."""
    excluded = {'selected_ids', 'run', 'source_execution', 'online_bundle', 'stage', 'path'}
    if isinstance(value, dict):
        return {k: aggregates(v) for k, v in value.items() if k not in excluded}
    if isinstance(value, list):
        return [aggregates(v) for v in value]
    if isinstance(value, str) and (value.startswith('/') or ':\\' in value or ':/ml_' in value):
        return '[external artifact location omitted]'
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('nonfinite public metric')
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); s, out = a.study, a.output
    if out.exists():
        raise ValueError('preserve previous report exports')
    paths = dict(freeze=s/'protocol/confirmation_models_policy_frozen.json',
                 neural=s/'confirmation/neural_confirmation.json',
                 review=s/'confirmation/review_assessment/summary.json',
                 decision=s/'confirmation/adoption_decision.json',
                 development_choice=s/'protocol/neural_development_choice.json')
    optional = dict(label_acquisition='reports/acquisition_selected_latest_development.json',
                    thresholds='reports/threshold_selected_latest_development.json',
                    encoding_comparison='reports/latest_development_encoding_comparison.json',
                    error_feature_choice='review_selected/error_feature_choice.json',
                    feature_ledger='selected_feature_ledger/summary.json')
    diagnostics = {}
    for name, relative in optional.items():
        if (s/relative).is_file():
            paths['development_'+name] = s/relative
            diagnostics[name] = read(s/relative)
    freeze, neural, review = validate(paths['freeze'], paths['neural'], paths['review'])
    verify_neural_numbers(freeze, neural)
    decision = read(paths['decision'])
    if any(decision.get(k) != v for k, v in choose(freeze, neural, review).items()):
        raise ValueError('decision changed after frozen assessment')
    for name in ['freeze', 'neural', 'review']:
        if decision['source_'+name+'_sha256'] != sha256_file(paths[name]):
            raise ValueError('decision and report sources differ')
    result = dict(version='public-GP-event-evidence-1',
                  original_source_sha256={k: sha256_file(v) for k, v in paths.items()},
                  public_freeze=dict(
                      frozen_utc=freeze['frozen_utc'],
                      confirmation_not_collected_at_freeze=freeze['confirmation_not_collected_at_freeze'],
                      latest_development_is_opened_old_confirmation=freeze['latest_development_is_opened_old_confirmation'],
                      plan_sha256=freeze['confirmation_plan_sha256'],
                      gates_sha256=freeze['gates_sha256'], gates=freeze['gates'],
                      implementation_sha256=freeze['implementation_sha256'],
                      perception_identity={k: v['perception_identity'] for k, v in freeze['perception_models'].items()},
                      review_bundles=[{k: v[k] for k in ['name', 'bundle_manifest_sha256', 'perception_identity']}
                                      for v in freeze['review_candidates']],
                      fallback_rule=freeze['fallback_rule']),
                  neural=neural, review=review, decision=decision,
                  development_choice=read(paths['development_choice']),
                  development_diagnostics=diagnostics,
                  limitations=['Same-map prospective roads, not a new city.',
                               'One optimizer seed and one selection draw per neural arm.',
                               'IoU/MAE use the 0–1 scale. Uncertainty is not a failure probability.',
                               'Windowed 10% review recall is distinct from live clip recording rate.',
                               'Native ROS and physical wheel/hardware evidence are reported separately.'])
    result = aggregates(result)
    out.mkdir(parents=True)
    evidence = out/'aggregate_evidence.json'
    evidence.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    lines = ['# GP default: prospective offline confirmation', '',
             f"Neural promotion: **{decision['neural_development_release_accepted']}**. "
             f"Accepted GP pair: **{decision['online_review_name']}**.", '',
             '## Version-matched neural results', '',
             '| Endpoint | Supported road-macro lane IoU | Near supported-error rate |',
             '|---|---:|---:|']
    for name in ['parent', 'selected']:
        value = neural[name]
        lines.append(f"| {name} | {value['supported_road_macro_iou']:.6f} | {value['near_supported_error_rate']:.6f} |")
    lo, hi = neural['paired_condition_bootstrap']['interval95']
    lines += ['', f"Lane IoU gain: **{neural['road_macro_iou_gain']:.6f}**; "
              f"paired weather/hour-block 95% interval [{lo:.6f}, {hi:.6f}].",
              'Primary evaluation uses the frozen JPEG90 approximation. Raw PNG is a separate secondary result.', '',
              '## Whole-image quality and 10% review', '',
              '| Candidate | Q / error columns | Supported-road MAE | 90% coverage | Weighted error recall | Random mean |',
              '|---|---|---:|---:|---:|---:|']
    for name, value in review['results'].items():
        lines.append(f"| {name} | {value['quality_columns']} / {value['error_columns']} | "
                     f"{value['supported_quality_road_macro_MAE']:.6f} | {value['supported_interval90_road_macro_coverage']:.6f} | "
                     f"{value['review']['utility_recall']:.6f} | {value['random100_mean']['utility_recall']:.6f} |")
    lines += ['', 'RF is a diagnostic control; it cannot replace the GP default after this confirmation.',
              'The aggregate JSON preserves error populations, the non-deployable GT oracle bound, raw secondary results, '
              'matched GP/random neural comparisons and failed gates. A failed outcome remains a failed outcome.']
    if 'label_acquisition' in diagnostics:
        acquisition = diagnostics['label_acquisition']
        lines += ['', '## GT exploration: opened-development diagnostic', '',
                  f"Baseline road-macro MAE: {acquisition['baseline_road_macro_mae']:.6f}. "
                  f"There are {acquisition['labels_per_fold']} requested labels per held-road fold.", '',
                  '| Selection | Updated road-macro MAE | Mean usable quality labels |',
                  '|---|---:|---:|']
        for name, value in acquisition['summary'].items():
            lines.append(f"| {name} | {value['mean_updated_road_mae']:.6f} | {value['mean_usable_labels']:.2f} |")
        lines += ['', 'Conditional GP information is an optional model-implied exploration criterion. '
                  'Its value must be measured after GT acquisition; this small diagnostic does not establish superiority over random. '
                  'Labels without sufficient whole-image lane support cannot condition the quality GP. '
                  'This is not a new independent test, a neural retraining experiment, or an online GT update.']
    lines += ['', '## Limits', '', *['- '+v for v in result['limitations']], '',
              '## Provenance', '', '[Aggregate metrics and original source hashes](aggregate_evidence.json). '
              'Row memberships and private paths were omitted; the public file hash is distinct from the original source hashes.']
    report = out/'README.md'; report.write_text('\n'.join(lines)+'\n')
    (out/'export_receipt.json').write_text(json.dumps(dict(
        source_sha256=sha256_file(Path(__file__)), original_source_sha256=result['original_source_sha256'],
        public_file_sha256={v.name: sha256_file(v) for v in [evidence, report]},
        selected_IDs_published=False, numeric_metrics_changed=False), indent=2)+'\n')
    print('VALIDATED AGGREGATE REPORT', out, flush=True)


if __name__ == '__main__':
    main()

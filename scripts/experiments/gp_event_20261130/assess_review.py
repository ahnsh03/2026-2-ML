"""Seal fixed GP/RF review selections before attaching offline GT counts."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import math
import sys

import numpy as np

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo))
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from scripts.experiments.final_cycle_20261129.select_review import metrics, environment_vectors
from scripts.experiments.final_cycle_20261129.assess_review import environment_summary, uncertainty_summary


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def judge(quality, coverage, recall, random_recall, support, gates):
    failed = []
    if not np.isfinite(quality) or quality > gates['review']['maximum_defined_quality_road_macro_MAE']:
        failed.append('quality_macro_MAE')
    if not np.isfinite(coverage) or coverage < gates['review']['minimum_empirical_interval90_coverage']:
        failed.append('interval90_coverage')
    if (recall is None or random_recall is None or not np.isfinite([recall,random_recall]).all()
            or random_recall <= 0 or recall < random_recall * gates['review']['minimum_weighted_error_recall_to_random_mean_ratio']):
        failed.append('weighted_recall_vs_random')
    if not support or any(n < gates['neural']['minimum_whole_quality_supported_rows_per_road'] for n in support.values()):
        failed.append('supported_quality_rows_per_road')
    return dict(passes=not failed, failed_gates=failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['freeze', 'source-index', 'environment-features', 'schema', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--role', choices=['development', 'confirmation'], default='confirmation')
    p.add_argument('--source-key',help='Preserve the original index key when an old confirmation is explicitly reopened as development')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve assessment evidence')
    spec = read(a.freeze)
    gates = spec['gates']
    schema = read(a.schema)
    index = read(a.source_index)
    source_key=a.source_key or a.role
    if a.role=='confirmation'and source_key!='confirmation':raise ValueError('fresh confirmation cannot change the source role')
    if source_key not in index:
        raise ValueError('the requested assessment role is absent from the index')
    source = index[source_key]['rows']
    ids, pixels = [r['sample_id'] for r in source], [r['pixel_sha256'] for r in source]
    if len(ids) != len(set(ids)) or len(pixels) != len(set(pixels)):
        raise ValueError('duplicate assessment source')
    if a.role == 'confirmation':
        root = a.source_index.parent.parent
        if read(root / 'COLLECTION_COMPLETE.json')['plan_sha256'] != spec['confirmation_plan_sha256']:
            raise ValueError('confirmation plan changed')
        before = list(root.glob('*_before.json'))
        if not before or any(datetime.fromisoformat(read(path)['utc']) < datetime.fromisoformat(spec['frozen_utc']) for path in before):
            raise ValueError('fresh confirmation collection predates model/policy freeze')
    a.output.mkdir(parents=True)
    windows = [np.arange(i, min(len(ids), i + gates['review']['fixed_window']))
               for i in range(0, len(ids), gates['review']['fixed_window'])]
    prepared = {}
    # Admission uses only RGB/output features, model predictions and a fixed budget.
    for candidate in spec['review_candidates']:
        name = candidate['name']
        path, bundle = Path(candidate['pack']), Path(candidate['bundle'])
        if sha256_file(bundle / 'bundle_manifest.json') != candidate['bundle_manifest_sha256']:
            raise ValueError('frozen bundle changed')
        model = SupportAwareReview(bundle, perception_identity=candidate['perception_identity'])
        receipt = read(path.with_suffix('.json'))
        validate_pack_perception(receipt, model.identity, 'model_state_dict')
        if (sha256_file(path) != receipt['sha256'] or receipt['index_sha256'] != sha256_file(a.source_index)
                or receipt['schema_sha256'] != sha256_file(path.parent / 'schema.json')
                or receipt['rgb_input_transform'] != model.spec['training_rgb_input_transform']):
            raise ValueError('assessment provenance or camera encoding changed')
        with np.load(path) as z:
            data = {k: z[k] for k in ['ids', 'pixel_sha256', 'input_pixel_sha256',
                'rgb', 'output', 'relations', 'uncertainty', 'morphology', 'site', 'hour', 'weather', 'xy']}
        if data['ids'].tolist() != ids or data['pixel_sha256'].tolist() != pixels:
            raise ValueError('cross-model assessment membership differs')
        x = feature_matrix(data, schema, model.columns)
        env = environment_vectors(data, a.environment_features, schema, model.environment)
        predictions = model.predict(x, env)
        selected = []
        for window in windows:
            pp = {k: v[window] for k, v in predictions.items()}
            take, _, _ = model.select_with_features(data['ids'][window], pp,
                math.ceil(len(window) * gates['review']['selection_fraction']), x[window], seed=301130)
            selected.extend(window[take].tolist())
        selection = np.asarray(selected, int)
        save(a.output / (name + '_RGB_selection.json'), dict(
            selected_ids=data['ids'][selection].tolist(), selected_rows=len(selection),
            source_pack_sha256=sha256_file(path), bundle_manifest_sha256=candidate['bundle_manifest_sha256'],
            GT_read_for_selection=False))
        np.savez_compressed(a.output / (name + '_predictions.npz'), ids=data['ids'], **predictions)
        prepared[name] = (candidate, model, data, predictions, selection)
    save(a.output / 'all_RGB_selections_frozen.json', dict(GT_read=False,
        selection_sha256={name: sha256_file(a.output / (name + '_RGB_selection.json')) for name in prepared},
        predictions_sha256={name: sha256_file(a.output / (name + '_predictions.npz')) for name in prepared}))
    results, reference_gt = {}, None
    for name, (candidate, model, data, pred, selected) in prepared.items():
        with np.load(candidate['pack']) as z:
            counts = z['counts'].copy()
        gt = counts[:, :, 0] + counts[:, :, 2]
        if reference_gt is not None and not np.array_equal(gt, reference_gt):
            raise ValueError('cross-model GT support differs')
        reference_gt = gt
        target = support_aware_targets(counts)
        value = metrics(selected, data, target)
        rng = np.random.default_rng(gates['review']['random_seed'])
        random = []
        for _ in range(gates['review']['random_controls']):
            chosen = np.concatenate([rng.choice(window, math.ceil(len(window) * gates['review']['selection_fraction']), replace=False) for window in windows])
            random.append(metrics(chosen, data, target))
        keys = ['utility_recall', 'utility_road_macro', 'near_error_road_macro', 'near_fn_recall', 'near_fp_recall']
        random_mean = {key: float(np.mean([r[key] for r in random if r[key] is not None]))
                       if any(r[key] is not None for r in random) else None for key in keys}
        oracle=np.concatenate([window[np.argsort(-target['review_utility'][window],kind='stable')
            [:math.ceil(len(window)*gates['review']['selection_fraction'])]]for window in windows])
        oracle_metrics=metrics(oracle,data,target)
        prevalence=dict(rows=len(ids),any_supported_error_frames=int(target['error_targets'].any(1).sum()),
            near_supported_error_frames=int(target['near']['error'].sum()),
            near_FN_frames=int(target['near']['false_negative'].sum()),near_FP_frames=int(target['near']['false_positive'].sum()),
            far_supported_error_frames=int(target['error_targets'][:,1].sum()),
            offroad_FP_frames=int(target['error_targets'][:,2].sum()),
            total_weighted_error_utility=float(target['review_utility'].sum()))
        truth = target['whole_frame_iou']
        valid = np.isfinite(truth) & (target['whole_gt_pixels'] >= gates['neural']['minimum_whole_quality_GT_pixels'])
        covered = (pred['interval90_lower'] <= truth) & (truth <= pred['interval90_upper'])
        by_road = {}
        for road in np.unique(data['site']):
            mask = valid & (data['site'] == road)
            by_road[str(road)] = dict(rows=int(mask.sum()),
                mae=float(np.abs(truth[mask] - pred['estimated_iou'][mask]).mean()) if mask.any() else None,
                interval90_coverage=float(covered[mask].mean()) if mask.any() else None)
        available = [v for v in by_road.values() if v['rows']]
        if not available:
            raise ValueError('no supported quality population')
        mae = float(np.mean([v['mae'] for v in available]))
        coverage = float(np.mean([v['interval90_coverage'] for v in available]))
        selected_no_error = value['selected_no_supported_error_fraction']
        results[name] = dict(perception_identity=model.identity, quality_kind=model.kind, error_kind=model.error_kind,
            quality_columns=len(model.quality_columns), error_columns=len(model.error_columns),
            whole_quality_supported_by_road=by_road, supported_quality_road_macro_MAE=mae,
            supported_interval90_road_macro_coverage=coverage,
            selected_supported_error_precision=1 - selected_no_error if selected_no_error is not None else None,
            review=value, random100_mean=random_mean,
            error_population=prevalence,
            windowed_GT_oracle_upper=dict(metrics=oracle_metrics,
                scope='GT-only descriptive upper bound at the same window and slot budget, without the forced audit slots. Not deployable and not used for adoption or checkpoint choice.'),
            gates=judge(mae, coverage, value['utility_recall'], random_mean['utility_recall'],
                        {k: v['rows'] for k, v in by_road.items()}, gates),
            environment=environment_summary(model, pred, data, target),
            error_GP_uncertainty_diagnostic=uncertainty_summary(pred, target, model.error_kind),
            selected_ids=data['ids'][selected].tolist(), source_pack_sha256=sha256_file(candidate['pack']),
            bundle_manifest_sha256=candidate['bundle_manifest_sha256'])
        model.verify_unchanged()
        print('REVIEW', name, mae, value['utility_recall'], results[name]['gates'], flush=True)
    report = dict(version='gp-event-version-matched-review-assessment-1', role=a.role, results=results,
        original_source_index_key=source_key,
        source_freeze_sha256=sha256_file(a.freeze), source_index_sha256=sha256_file(a.source_index),
        environment_features_sha256=sha256_file(a.environment_features), source_sha256=sha256_file(Path(__file__)),
        selection_before_GT=True, no_post_confirmation_retuning=True,
        scope='Whole-image IoU and fixed offline supported-error targets. Windowed10% review is a benchmark distinct from live event clip rates. SDK metadata are diagnostic labels, not online inputs; no visibility/safety ground truth claim.')
    save(a.output / 'summary.json', report)
    (a.output / '_SUCCESS').write_text(sha256_file(a.output / 'summary.json') + '\n')


if __name__ == '__main__':
    main()

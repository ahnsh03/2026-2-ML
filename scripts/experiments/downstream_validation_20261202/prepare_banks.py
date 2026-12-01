"""Seal RGB/output-only selectors before joining already available offline GT.

This is an explicitly reopened offline pool, not a prospective annotation
trial. Simulator tags are used for reporting only; RGB balancing uses the
frozen appearance centers. No candidate y/counts array is loaded to select.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import json
import numpy as np

from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.compact_iou_policy import apply_iou_policy
from quality_estimation.perception_identity import identity_from_adaptation, load_adaptation
from quality_estimation.spatial_identity import validate_pack_perception


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def balanced_indices(groups, budget, *, scores=None, seed=0):
    """Equal frozen RGB-cluster quotas with deterministic capacity fallback."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    bins = {str(g): np.flatnonzero(groups == g).tolist() for g in np.unique(groups)}
    quota = {g: 0 for g in bins}
    for _ in range(budget):
        available = [g for g in bins if quota[g] < len(bins[g])]
        if not available:
            raise ValueError('budget exceeds the distinct candidate population')
        g = min(available, key=lambda g: (quota[g], g))
        quota[g] += 1
    chosen = []
    for g, indices in sorted(bins.items()):
        if scores is None:
            order = rng.permutation(indices).tolist()
        else:
            order = sorted(indices, key=lambda i: (-float(scores[i]), i))
        chosen.extend(order[:quota[g]])
    return np.asarray(chosen), quota


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise ValueError('preserve a sealed admission decision')
    spec = read(a.config)
    parent = identity_from_adaptation(spec['parent_run'])
    _, _, members = load_adaptation(spec['parent_run'])
    exposed_ids = {r['sample_id'] for r in members}
    exposed_pixels = {r['pixel_sha256'] for r in members}
    models = {k: SupportAwareReview(Path(v), perception_identity=parent)
              for k, v in spec['bundles'].items()}
    common, cluster, legacy = [models[k] for k in ['common', 'cluster', 'legacy']]
    for name in ['quality_model.npz', 'error_model.npz']:
        if sha256_file(common.root/name) != sha256_file(cluster.root/name):
            raise ValueError('conditional and common controls must share exact GPs')
    if sha256_file(cluster.root/'quality_model.npz') != sha256_file(legacy.root/'quality_model.npz'):
        raise ValueError('this selector study must keep whole-quality GP fixed')
    allowed = ['ids', 'rgb', 'output', 'relations', 'uncertainty', 'morphology', 'pixel_sha256']
    rows, rank, predicted_quality, groups, records = [], defaultdict(list), [], [], []
    seen_ids, seen_pixels = set(), set()
    for source in spec['sources']:
        receipt = read(Path(source['pack']).with_suffix('.json'))
        validate_pack_perception(receipt, parent, 'model_state_dict')
        if receipt['sha256'] != sha256_file(Path(source['pack'])):
            raise ValueError('candidate feature pack changed')
        schema = read(source['schema'])
        original = read(source['index'])[source['key']]['rows']
        with np.load(source['pack'], allow_pickle=False) as z:
            data = {k: z[k] for k in allowed}
        if data['ids'].tolist() != [r['sample_id'] for r in original]:
            raise ValueError('candidate membership order differs')
        if data['pixel_sha256'].tolist() != [r['pixel_sha256'] for r in original]:
            raise ValueError('candidate original pixels differ')
        keep = []
        for i, r in enumerate(original):
            if (r['sample_id'] in exposed_ids or r['pixel_sha256'] in exposed_pixels
                    or r['sample_id'] in seen_ids or r['pixel_sha256'] in seen_pixels):
                continue
            keep.append(i);seen_ids.add(r['sample_id']);seen_pixels.add(r['pixel_sha256'])
        data = {k: v[keep] for k, v in data.items()}
        original = [original[i] for i in keep]
        q = cluster.model.predict_mean(feature_matrix(data, schema, cluster.quality_columns))[:, 0].clip(0, 1)
        new_errors = cluster.errors.predict_mean(feature_matrix(data, schema, cluster.error_columns))
        old_errors = legacy.errors.predict_mean(feature_matrix(data, schema, legacy.error_columns))
        environment = cluster.environment.predict(feature_matrix(data, schema, cluster.environment.columns))
        fraction = feature_matrix(data, schema, ['global.lane_fraction'])[:, 0]
        for key, model in [('CommonIoU', common), ('ClusterIoU', cluster)]:
            result = apply_iou_policy(q, new_errors@model.weights, fraction,
                                      environment, model.iou_conditioning, error_scores=new_errors)
            rank[key].extend(result['review_rank_score'])
        rank['LegacyGP'].extend(old_errors@legacy.weights)
        groups.extend(environment['environment_cluster']);predicted_quality.extend(q)
        rows.extend(dict(r, pool_origin=source['name']) for r in original)
        # Mean-only is an established API. Check the same numerical operation
        # against full prediction before using it to reduce selector cost.
        x = feature_matrix(data, schema, cluster.error_columns)[:17]
        difference = float(np.max(np.abs(cluster.errors.predict_mean(x)-cluster.errors.predict(x, observation=False)[0])))
        if difference > 1e-10:
            raise ValueError('mean-only selector computation changed')
        records.append(dict(name=source['name'], source_rows=len(keep),
            source_pack_sha256=sha256_file(Path(source['pack'])),
            source_index_sha256=sha256_file(Path(source['index'])), full_vs_mean_maximum_difference=difference))
        print('SCORED SOURCE', source['name'], len(keep), flush=True)
    rank = {k: np.asarray(v) for k, v in rank.items()}
    groups = np.asarray(groups)
    entry = float(spec['legacy_entry'])
    eligible = {k: int((v >= (entry if k == 'LegacyGP' else 1)).sum()) for k, v in rank.items()}
    budget = min(spec['maximum_budget'], min(eligible.values()))//256*256
    if budget < spec['minimum_budget']:
        raise ValueError('insufficient threshold-eligible new rows for the declared budget range')
    chosen = {k: np.asarray(sorted(range(len(rows)), key=lambda i: (-float(v[i]), rows[i]['sample_id']))[:budget])
              for k, v in rank.items()}
    rng = np.random.default_rng(spec['selection_seed'])
    chosen['UniformRandom'] = rng.choice(len(rows), budget, replace=False)
    chosen['RGBBalancedRandom'], quotas = balanced_indices(groups, budget, seed=spec['selection_seed'])
    chosen['RGBBalancedRisk'], _ = balanced_indices(groups, budget, scores=rank['ClusterIoU'])
    a.output.mkdir(parents=True)
    fields = ['sample_id', 'image', 'view', 'site', 'weather', 'hour', 'xy',
              'pixel_sha256', 'parent_session_id', 'pool_origin']
    outcomes = {}
    for arm, selected in chosen.items():
        records_arm = [dict(**{k: rows[i][k] for k in fields},
            environment_cluster=int(groups[i]), uses_GT_for_selection=False,
            admission_approved=False, label_status='offline_GT_join_pending') for i in selected]
        rgb = a.output/(arm+'_RGB_admissions.jsonl')
        rgb.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in records_arm))
        outcomes[arm] = dict(rows=len(selected), admission_manifest_sha256=sha256_file(rgb),
            cluster_counts=dict(Counter(str(groups[i]) for i in selected)),
            hour_counts=dict(Counter(str(rows[i]['hour']) for i in selected)),
            weather_counts=dict(Counter(str(rows[i]['weather']) for i in selected)),
            source_counts=dict(Counter(rows[i]['pool_origin'] for i in selected)),
            dark_clock_fraction=float(np.mean([rows[i]['hour'] in [1,3,5,17,19,23] for i in selected])))
    report = dict(version='downstream-frozen-admissions-1', created_utc=datetime.now(timezone.utc).isoformat(),
        source_config_sha256=sha256_file(a.config), source_sha256=sha256_file(Path(__file__)),
        perception_identity=parent, candidate_rows=len(rows), budget=budget,
        threshold_eligible_counts=eligible, RGB_balanced_quotas=quotas,
        candidate_GT_arrays_loaded=False, candidate_Semantic_files_opened=False,
        GT_excluded_pack_keys=['y','counts'], sources=records, arms=outcomes,
        overlap={x:{y:len(set(chosen[x])&set(chosen[y])) for y in chosen} for x in chosen},
        bundles={k:sha256_file(v.root/'bundle_manifest.json') for k,v in models.items()},
        scope='Already opened offline capture pools reassigned to incremental NN training. '
              'Bank decisions use RGB/output features only, before the explicit GT join below. '
              'Uniform RGB quotas may include below-trigger examples and require a separate '
              'exploration/diversity admission mechanism online; no equivalent event rate claim.')
    save(a.output/'selection.json', report)
    (a.output/'_SELECTION_SEALED').write_text(sha256_file(a.output/'selection.json')+'\n')
    # Only after sealing the RGB decisions do we expose Semantic paths to the
    # training/cache stage. Source files are referenced, never copied here.
    for arm, selected in chosen.items():
        linked = [dict(rows[i], adaptation_role='candidate_pool', source_role='after_r3_training',
            admission_approved=True, admission_reason='Offline GT join after frozen feature-only selection',
            selection_manifest_sha256=outcomes[arm]['admission_manifest_sha256']) for i in selected]
        (a.output/(arm+'_GT_join.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in linked))
    all_rows = [dict(r, adaptation_role='candidate_pool', source_role='after_r3_training') for r in rows]
    (a.output/'all_pool_GT_join.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in all_rows))
    print('SEALED DOWNSTREAM BANKS', len(rows), budget, eligible, flush=True)


if __name__ == '__main__':
    main()

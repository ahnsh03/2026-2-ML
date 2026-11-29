"""Bounded, group-held-out GP tuning using the fitting population only."""
from pathlib import Path
import argparse
import itertools
import json
import time
import sys
import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception, validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.tolerant_review import tolerant_targets, tolerant_review_definition
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.review_feature_recipe import resolve_review_features, review_implementation_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['reference-bundle', 'fit-pack', 'fit-index', 'target-pack', 'schema', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--radius', type=int, default=1)
    p.add_argument('--feature-recipe', type=Path)
    p.add_argument('--compact-grid', action='store_true',
                   help='Compare the two previously specified short/long kernel recipes')
    p.add_argument('--interaction-grid', action='store_true',
                   help='Compare sums/products of group kernels, using the fitting folds only')
    p.add_argument('--retain', type=int, default=3)
    a = p.parse_args()
    implementation=review_implementation_snapshot()
    if a.output.exists() or not 1 <= a.retain <= 3:
        raise ValueError('preserve a bounded GP tuning run')
    model = SupportAwareReview(a.reference_bundle)
    receipt = json.loads(a.fit_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt, model.identity, 'model_state_dict')
    if receipt['sha256'] != sha256_file(a.fit_pack):
        raise ValueError('fitting pack changed')
    with np.load(a.fit_pack) as z:
        data = {k: z[k] for k in z.files}
    role_sha = require_fitting_population(data['ids'].tolist(), a.fit_index, receipt)
    tr = json.loads(a.target_pack.with_suffix('.json').read_text())
    if tr['sha256'] != sha256_file(a.target_pack) or tr['perception_identity'] != model.identity:
        raise ValueError('target identity or bytes differ')
    with np.load(a.target_pack) as z:
        for key in ['ids', 'input_pixel_sha256']:
            if not np.array_equal(z[key], data[key]):
                raise ValueError('target membership or RGB differs')
        target = tolerant_targets(z['stats_r' + str(a.radius)])
    schema = json.loads(a.schema.read_text())
    columns, feature_groups = resolve_review_features(model, schema, a.feature_recipe)
    x = feature_matrix(data, schema, columns)
    groups = data['group']
    folds = list(GroupKFold(3).split(x, groups=groups))
    critical = target['error_targets'][:, [0, 2]].astype(bool).any(1)
    if len(np.unique(critical)) != 2:
        raise ValueError('fitting data need critical and review-normal scenes')
    a.output.mkdir(parents=True)
    base = dict(feature_groups=feature_groups,
                task_correlation=0., kernel_group_weights=None)
    candidates = []
    grid = list(itertools.product(['additive', 'isotropic'], [1.4, 2.8, 5.6], [.01, .03, .1]))
    if a.compact_grid:
        grid = [('additive', 1.4, .1), ('additive', 2.8, .03)]
    if a.interaction_grid:
        if a.compact_grid:
            raise ValueError('choose one bounded tuning grid')
        grid = [('additive', 1.4, .1)] + list(itertools.product(
            ['product', 'additive_product'], [1.4, 2.8], [.03, .1]))
    for mode in ['binary_events', 'continuous_severity']:
        y = target['error_targets'] if mode == 'binary_events' else target['severity']
        ranked = []
        for kernel, length, noise in grid:
            began = time.monotonic()
            params = dict(base, kernel_mode=kernel, length_multiplier=length, noise_variance=noise)
            oof = np.full(y.shape, np.nan)
            for train, valid in folds:
                if set(groups[train]) & set(groups[valid]):
                    raise ValueError('fitting fold road groups overlap')
                gp = SpatialQualityGP(**params).fit(x[train], y[train])
                oof[valid] = gp.predict(x[valid], observation=False)[0]
            if not np.isfinite(oof).all():
                raise ValueError('incomplete OOF predictions')
            score = oof[:, 0] + .5 * oof[:, 2]
            ap = float(average_precision_score(critical, score))
            mae = float(mean_absolute_error(y[:, [0, 2]], np.clip(oof[:, [0, 2]], 0, 1)))
            record = dict(target_mode=mode, parameters=params,
                          critical_average_precision=ap, near_offroad_MAE=mae,
                          seconds=time.monotonic() - began)
            ranked.append((record, oof))
            print('CV COMPLETE', mode, kernel, length, noise, ap, mae, flush=True)
        ranked.sort(key=lambda pair: (-pair[0]['critical_average_precision'], pair[0]['near_offroad_MAE']))
        for rank, (record, oof) in enumerate(ranked):
            record['within_target_rank'] = rank + 1
            if rank < a.retain:
                name = mode + '_rank' + str(rank + 1)
                definition = tolerant_review_definition(a.radius, mode)
                gp = SpatialQualityGP(**record['parameters']).fit(x, y)
                if implementation!=review_implementation_snapshot():
                    raise ValueError('GP/target implementation changed during tuning; preserve and rerun')
                gp.feature_names_ = np.array(columns)
                gp.target_names_ = np.array(definition['error_target_names'])
                gp.profile_version_ = np.array(schema['profile'])
                gp.regions_sha256_ = np.array(schema['regions_sha256'])
                bind_model_perception(gp, model.identity, 'model_state_dict')
                path = a.output / (name + '.npz')
                gp.save(path)
                if not np.array_equal(gp.predict(x[:32])[0], SpatialQualityGP.load(path).predict(x[:32])[0]):
                    raise ValueError('saved GP differs')
                np.savez_compressed(a.output / (name + '_oof.npz'),
                                    ids=data['ids'], error=oof, critical=critical)
                record.update(model_file=path.name, model_sha256=sha256_file(path),
                    execution_environment=dict(python=sys.version.split()[0],numpy=np.__version__,
                        scipy=scipy.__version__,sklearn=sklearn.__version__),
                    definition=definition, target_definition_sha256=visibility_definition_sha256(definition),
                    fitted_rows=len(x), columns=columns,
                    feature_recipe_sha256=sha256_file(a.feature_recipe)if a.feature_recipe else None,
                    implementation_sha256=implementation,
                    perception_identity=model.identity, fitting_pack_sha256=sha256_file(a.fit_pack),
                    role_index_sha256=role_sha, target_pack_sha256=sha256_file(a.target_pack),
                    source_sha256=sha256_file(Path(__file__)), whole_IoU_target_changed=False)
                path.with_suffix('.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
                print('RETAINED', name, flush=True)
            candidates.append(record)
    report = dict(records=candidates, selection='Pooled 3-fold group-held-out critical-error AP; near/offroad MAE tie-break',
        critical_target='near FN/FP or offroad FP; far-only deficit excluded from critical target',
        CV_utility_weights=[1., 0., .5], folds=[dict(training_rows=len(t), validation_rows=len(v),
            validation_groups=sorted(set(groups[v].tolist()))) for t,v in folds],
        fitting_role_index_sha256=role_sha, source_sha256=sha256_file(Path(__file__)),
        Dev_or_Cal_used=False, whole_frame_IoU_model_retrained=False)
    if implementation!=review_implementation_snapshot():
        raise ValueError('GP/target implementation changed during tuning; preserve and rerun')
    (a.output / 'complete.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

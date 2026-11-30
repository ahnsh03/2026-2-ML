"""Fit a scalar component GP with image/site-disjoint, fitting-only selection.

Component labels are attached offline. Calibration/development targets never
select the component sample or kernel. This tool does not publish a runtime.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from common.bridge import sha256_file
from quality_estimation.component_quality import FEATURES, GROUPS
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def frame_aggregate(pack, component_values):
    offsets = pack['offsets']
    sums = np.r_[0, np.cumsum(component_values * pack['areas'])]
    pixels = np.r_[0, np.cumsum(pack['areas'])]
    total = pixels[offsets[1:]] - pixels[offsets[:-1]]
    mean = np.divide(sums[offsets[1:]] - sums[offsets[:-1]], total,
                     out=np.zeros(len(total)), where=total > 0)
    return mean, total


def frame_targets(pack):
    offsets = pack['offsets']
    pixels = np.r_[0, np.cumsum(pack['areas'])]
    hits = np.r_[0, np.cumsum(pack['matched'])]
    total = pixels[offsets[1:]] - pixels[offsets[:-1]]
    hit = hits[offsets[1:]] - hits[offsets[:-1]]
    fraction = np.divide(total-hit, total, out=np.zeros(len(total)), where=total > 0)
    # Integer matched support avoids floating summation changing boundary labels.
    event = (total >= 50) & (hit < .8*total)
    return fraction, total, event


def sample_components(offsets, areas, metadata, frames, budget, seed):
    """No labels: first chance per image, then unique area-weighted components."""
    rng = np.random.default_rng(seed)
    owner = np.repeat(np.arange(len(offsets)-1), np.diff(offsets))
    buckets = {}
    for i in frames:
        if offsets[i+1] == offsets[i]:
            continue
        key = (str(metadata['group'][i]), int(metadata['weather'][i]), int(metadata['hour'][i]))
        buckets.setdefault(key, []).append(i)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    order = []
    while any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key]:
                order.append(buckets[key].pop())
    chosen = []
    for i in order[:budget]:
        indices = np.arange(offsets[i], offsets[i+1])
        chosen.append(int(rng.choice(indices, p=areas[indices]/areas[indices].sum())))
    available = np.flatnonzero(np.isin(owner, frames))
    remaining = np.setdiff1d(available, chosen)
    extra = min(budget-len(chosen), len(remaining))
    if extra:
        chosen += rng.choice(remaining, extra, replace=False,
                             p=areas[remaining]/areas[remaining].sum()).tolist()
    return np.sort(np.asarray(chosen, int))


def validate(pack):
    n = len(pack['frame_ids'])
    offsets, areas, x, y = [pack[k] for k in ['offsets', 'areas', 'X', 'y']]
    if (offsets.shape != (n+1,) or offsets.dtype.kind not in 'iu'
            or offsets[0] != 0 or offsets[-1] != len(areas)
            or (np.diff(offsets) < 0).any() or (np.diff(offsets) > 64).any()
            or x.shape != (len(areas), len(FEATURES)) or y.shape != areas.shape
            or areas.dtype.kind not in 'iu' or (areas <= 0).any() or not np.isfinite(x).all()
            or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any()
            or pack['matched'].shape != areas.shape or pack['matched'].dtype.kind not in 'iu'
            or (pack['matched'] < 0).any() or (pack['matched'] > areas).any()
            or len(set(pack['frame_ids'].tolist())) != n):
        raise ValueError('invalid bounded component table or unique frame membership')
    np.testing.assert_allclose(y, 1-pack['matched']/areas, rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['component-packs', 'fit-index', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[1000, 2500])
    parser.add_argument('--seed', type=int, default=301130)
    args = parser.parse_args()
    if args.output.exists() or any(not 2 <= n <= 2500 for n in args.budgets):
        raise ValueError('preserve artifacts and bounded exact-GP budgets')
    root = args.component_packs
    schema = json.loads((root/'schema.json').read_text())
    if (schema['ordered_features'] != list(FEATURES)
            or schema['feature_groups'] != list(GROUPS)
            or schema['profile'] != 'roi9-front-v1'):
        raise ValueError('component feature schema differs')
    roles = ['quality_fit', 'calibration', 'development']
    data, receipts = {}, {}
    for role in roles:
        path = root/(role+'.npz')
        receipt = json.loads(path.with_suffix('.json').read_text())
        if (receipt['sha256'] != sha256_file(path)
                or receipt['schema_sha256'] != sha256_file(root/'schema.json')):
            raise ValueError('component pack bytes or schema changed')
        data[role], receipts[role] = load(path), receipt
        validate(data[role])
    fit = data['quality_fit']
    require_fitting_population(fit['frame_ids'].tolist(), args.fit_index, receipts['quality_fit'])
    identity = receipts['quality_fit']['perception_identity']
    if any(r['perception_identity'] != identity for r in receipts.values()):
        raise ValueError('component packs belong to different perception versions')
    for i, left in enumerate(roles):
        for right in roles[i+1:]:
            for key in ['frame_ids', 'pixel_sha256', 'input_pixel_sha256']:
                if set(data[left][key].tolist()) & set(data[right][key].tolist()):
                    raise ValueError('cross-role duplicate frame or decoded RGB')
    args.output.mkdir(parents=True)
    owner = np.repeat(np.arange(len(fit['frame_ids'])), np.diff(fit['offsets']))
    folds = list(GroupKFold(3).split(fit['frame_ids'], groups=fit['group']))
    true, pixels, event = frame_targets(fit)
    supported = pixels >= 50
    if len(np.unique(event[supported])) < 2:
        raise ValueError('component error assessment needs both supported classes')
    recipes = [dict(kernel_mode=kernel, length_multiplier=length,
                    noise_variance=noise, task_correlation=0., feature_groups=list(GROUPS))
               for kernel in ['isotropic', 'additive', 'additive_product']
               for length, noise in [(1.4, .1), (2.8, .03)]]

    def cross_validate(job):
        budget, parameters = job
        began = time.monotonic()
        oof = np.full(len(fit['y']), np.nan)
        fold_records = []
        for number, (train, validation) in enumerate(folds):
            selected = sample_components(fit['offsets'], fit['areas'], fit, train,
                                         budget, args.seed+number)
            take = np.isin(owner, validation)
            assert not np.isin(owner[selected], validation).any()
            gp = SpatialQualityGP(**parameters).fit(fit['X'][selected], fit['y'][selected])
            oof[take] = gp.predict_mean(fit['X'][take])[:, 0]
            fold_records.append(dict(fold=number, training_components=len(selected),
                training_frames=len(np.unique(owner[selected])),
                component_indices_sha256=array_sha(selected),
                training_frame_ids_sha256=array_sha(fit['frame_ids'][np.unique(owner[selected])])))
        assert np.isfinite(oof).all()
        predicted, _ = frame_aggregate(fit, oof)
        result = dict(budget=budget, parameters=parameters,
            AP=float(average_precision_score(event[supported], predicted[supported])),
            MAE=float(mean_absolute_error(true[supported], np.clip(predicted[supported], 0, 1))),
            folds=fold_records, seconds=time.monotonic()-began)
        print('FIT CV', budget, parameters['kernel_mode'], parameters['length_multiplier'],
              result['AP'], result['MAE'], flush=True)
        return result

    jobs = [(budget, recipe) for budget in args.budgets for recipe in recipes]
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(cross_validate, jobs))
    highest = max(r['AP'] for r in records)
    winner = min([r for r in records if r['AP'] >= highest-.01],
                 key=lambda r: (r['budget'], -r['AP'], r['MAE']))
    selected = sample_components(fit['offsets'], fit['areas'], fit,
                                 np.arange(len(fit['frame_ids'])), winner['budget'], args.seed)
    gp = SpatialQualityGP(**winner['parameters']).fit(fit['X'][selected], fit['y'][selected])
    gp.feature_names_ = np.array(FEATURES)
    gp.target_names_ = np.array(['near_component_unmatched_prediction_fraction_r1'])
    gp.profile_version_ = np.array(schema['profile'])
    gp.regions_sha256_ = np.array(schema['regions_sha256'])
    bind_model_perception(gp, identity, 'model_state_dict')
    gp.save(args.output/'GP.npz')
    np.savez_compressed(args.output/'fit_indices.npz', component_indices=selected,
        image_indices=owner[selected], image_ids=fit['frame_ids'][owner[selected]])
    metrics = {}
    for role, pack in data.items():
        prediction = gp.predict_mean(pack['X'])[:, 0]
        mean, area = frame_aggregate(pack, prediction)
        truth, _, positive = frame_targets(pack)
        support = area >= 50
        np.savez_compressed(args.output/(role+'_predictions.npz'), ids=pack['frame_ids'],
            component_mean=prediction, frame_mean=mean, frame_true_FP_fraction=truth,
            predicted_pixels=area)
        metrics[role] = dict(images=len(mean), supported=int(support.sum()),
            positives=int(positive.sum()),
            AP=float(average_precision_score(positive[support], mean[support]))
                if positive[support].any() else None,
            MAE=float(mean_absolute_error(truth[support], np.clip(mean[support], 0, 1))))
    report = dict(version='component-GP-fit-prototype-1', fitting_only_CV=records,
        winner=winner, fitting_components=len(selected),
        fitting_images=len(np.unique(owner[selected])), component_count=len(fit['y']),
        sampling='GT-independent source/weather/hour image round-robin; first component area-weighted, additional unique area-weighted components',
        seed=args.seed, perception_identity=identity, model_sha256=sha256_file(args.output/'GP.npz'),
        component_schema_sha256=sha256_file(root/'schema.json'),
        fitting_role_index_sha256=sha256_file(args.fit_index),
        source_packs={r:sha256_file(root/(r+'.npz')) for r in roles},
        predictions=metrics, source_sha256=sha256_file(Path(__file__)),
        automatic_publication=False, confirmation_accessed=False)
    (args.output/'GP.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (args.output/'_SUCCESS').write_text(report['model_sha256']+'\n')
    print('FIT COMPLETE; NOT A RUNTIME RELEASE', winner, metrics, flush=True)


if __name__ == '__main__':
    main()

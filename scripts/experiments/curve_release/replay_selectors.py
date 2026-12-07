"""Replay published fitted estimators on frozen features with a CPU.

Run at repository root with PYTHONPATH=src. Downloads are checked against the
repository digests before any fitted scikit-learn objects are deserialized.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np

from quality_estimation.compact_environment import assignment, descriptors, raw_columns
from quality_estimation.spatial_gp import SpatialQualityGP

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / 'scripts/experiments/three_round_corrected_20261207/locked'
INDEX = ROOT / 'docs/experiments/controlled-202612'
ARMS = ('OLS', 'RF', 'GP')


def checked(folder, name, study):
    digest_file = INDEX / f'{study}-SHA256SUMS.txt'
    digests = {name: digest for digest, name in (line.split('  ', 1) for line in digest_file.read_text().splitlines())}
    path = folder / name
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digests[name]:
            raise ValueError(f'Unexpected release asset: {name}')
    return ZipFile(path)


def features(archive, prefix, parent=None):
    parts = {key: [] for key in ('ids', 'x', 'env')}
    for name in sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith('.npz')):
        with np.load(BytesIO(archive.read(name))) as shard:
            if parent is not None and str(shard['parent']) != parent:
                raise ValueError(f'Different parent in {name}')
            for key in parts:
                parts[key].append(shard[key])
    return {key: np.concatenate(shards) for key, shards in parts.items()}


def appearance_groups(values, spec):
    centers, distances = assignment(descriptors(values, raw_columns('photometric8'), 'photometric8'),
                                    spec['mean'], spec['scale'], spec['centers'])
    limits = np.asarray(spec['limits'])[centers]
    return np.where(distances > limits, 3, np.array([0, 0, 1, 2, 2])[centers])


def percentile(raw, ref):
    return (np.searchsorted(ref, raw, 'left') + np.searchsorted(ref, raw, 'right')) / (2 * len(ref))


def predict(archive, model_path, reference_path, arm, x, weights):
    model_bytes = BytesIO(archive.read(model_path))
    if arm == 'GP':
        model = SpatialQualityGP.load(model_bytes)
        pred = model.predict_mean(x)
    else:
        model = joblib.load(model_bytes)
        if arm == 'RF':
            model.n_jobs = 1
        pred = model.predict(x)
    ref = np.sort(np.load(BytesIO(archive.read(reference_path))))
    raw = pred[:, 1:] @ weights
    return np.column_stack([np.clip(pred[:, 0], 0, 1), pred[:, 1:], percentile(raw, ref)]), ref


def replay_independent(folder, count, collection, appearance, weights):
    with checked(folder, 'independent-evidence.zip', 'independent') as evidence, \
         checked(folder, 'independent-selectors.zip', 'independent') as models:
        feat = features(evidence, collection + '/features/')
        with np.load(BytesIO(evidence.read(collection + '/selection/scores.npz'))) as scores:
            np.testing.assert_array_equal(feat['ids'], scores['ids'])
            for fold in range(5):
                idx = np.flatnonzero(scores['fold'] == fold)[:count]
                if not len(idx):
                    raise ValueError('No samples for fold')
                np.testing.assert_array_equal(appearance_groups(feat['env'][idx], appearance[fold]),
                                              scores['group'][idx])
                for arm in ARMS:
                    path = f'selectors/fold{fold}/{arm}'
                    ext = '.npz' if arm == 'GP' else '.joblib'
                    actual, _ = predict(models, path + ext, path + '_ref.npy', arm, feat['x'][idx], weights)
                    np.testing.assert_allclose(actual, scores[arm][idx], rtol=0, atol=1e-8)
                print(f'Fold {fold}: {len(idx)} frames, environment group and three estimators verified.')


def admission_order(ids, prediction, thresholds, budget):
    eligible = prediction[:, 0] < thresholds
    ok = np.flatnonzero(eligible)
    ranked = ok[np.lexsort((ids[ok], -prediction[ok, 4]))]
    gap = max(0, budget - len(ranked))
    if gap:
        rest = np.flatnonzero(~eligible)
        margin = prediction[rest, 0] - thresholds[rest]
        backup = rest[np.lexsort((ids[rest], margin))]
        ranked = np.concatenate((ranked, backup[:gap]))
    return ids[ranked[:budget]], int(eligible.sum()), gap


def verify_priority(computed, stored, ref, weights):
    # An RF average differing by a few floating-point bits can fall on the other
    # side of an exactly equal calibration value. Its percentile is a step function.
    mismatched = np.flatnonzero(np.abs(computed[:, 4] - stored[:, 4]) > 1e-8)
    if len(mismatched):
        raw = computed[mismatched, 1:4] @ weights
        eps = 8 * np.spacing(np.maximum(1.0, np.abs(raw)))
        observed = stored[mismatched, 4]
        if np.any((observed < percentile(raw - eps, ref)) | (observed > percentile(raw + eps, ref))):
            raise ValueError('A replayed priority differs beyond numerical calibration ties')
    return len(mismatched)


def replay_cumulative(folder, collection, appearance, weights, gates, budget):
    with checked(folder, 'cumulative-evidence.zip', 'cumulative') as evidence:
        for arm in ARMS:
            archive_name = f'cumulative-{collection}-{arm.lower()}.zip'
            base = f'{collection}/{arm}/'
            with checked(folder, archive_name, 'cumulative') as models:
                selected = json.loads(models.read(base + 'selected.json'))
                score_bytes = evidence.read(base + 'scores.npz')
                if hashlib.sha256(score_bytes).hexdigest() != selected['scores']:
                    raise ValueError(f'Different frozen scores for {base}')
                parent = selected['parent']
                feat = features(evidence, base + 'candidate/', parent)
                with np.load(BytesIO(score_bytes)) as scores:
                    if str(scores['parent']) != parent:
                        raise ValueError(f'Different parent model for {base}')
                    ids = feat['ids']
                    np.testing.assert_array_equal(ids, scores['ids'])
                    groups = np.full(len(ids), -1, dtype=int)
                    prediction = np.full((len(ids), 5), np.nan)
                    ties = 0
                    stored = scores['pred']
                    for fold in range(5):
                        idx = np.flatnonzero(scores['fold'] == fold)
                        groups[idx] = appearance_groups(feat['env'][idx], appearance[fold])
                        path = base + f'selector/fold{fold}/'
                        name = 'model.npz' if arm == 'GP' else 'model.joblib'
                        computed, ref = predict(models, path + name, path + 'ref.npy', arm, feat['x'][idx], weights)
                        prediction[idx] = computed
                        ties += verify_priority(computed, stored[idx], ref, weights)
                    np.testing.assert_array_equal(groups, scores['group'])
                    np.testing.assert_allclose(prediction[:, :4], stored[:, :4], rtol=0, atol=1e-8)
                order, eligible, gap = admission_order(ids, prediction, gates[groups], budget)
                np.testing.assert_array_equal(order, selected['ids'])
                if (eligible, gap) != (selected['eligible'], selected['backfilled']):
                    raise ValueError(f'Different admission counts for {base}')
                print(f'{collection} {arm}: {len(ids):,} candidate scores verified across five folds, '
                      f'all {len(order):,} ordered admissions reproduced, {ties} numerical calibration ties.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('downloads', type=Path)
    parser.add_argument('--per-fold', type=int, help='independent replay only, default 12')
    parser.add_argument('--collection', choices=('round2', 'round3'), default='round2')
    parser.add_argument('--cumulative', action='store_true', help='recreate every score and the full admission order')
    args = parser.parse_args()
    if args.per_fold is not None and (args.per_fold < 1 or args.cumulative):
        parser.error('--per-fold requires a positive integer in independent mode')
    policy = json.loads((LOCK / 'experiment.json').read_text())['policy']
    weights = np.asarray(policy['weights_near_far_upper_hood'])
    appearance = json.loads((LOCK / 'appearance-model.json').read_text())['fitted']
    if args.cumulative:
        gates = np.asarray([policy['environment_iou_gates'][g] for g in ('0+1', '2', '3+4', 'OOD')])
        replay_cumulative(args.downloads, args.collection, appearance, weights, gates, policy['admissions_per_round'])
    else:
        replay_independent(args.downloads, args.per_fold or 12, args.collection, appearance, weights)

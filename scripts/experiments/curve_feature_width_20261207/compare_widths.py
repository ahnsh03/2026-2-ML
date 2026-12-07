"""Post-hoc feature-width comparison on the frozen December 5 m-v6 development pool."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score

dest = Path(__file__).resolve().parent
base = dest.parent / 'pilot_20480_20261205/revalidation'
archive = base / 'nonjunction_cycle/gp'
sys.path.insert(0, str(base))
from compare_gp import choose, percentile, WEIGHTS
from four_group_support import top
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.spatial_gp import SpatialQualityGP


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metrics = read(archive / 'metrics.json')
    features = read(base / 'gp_report.json')
    schema = read(base / 'features/schema.json')
    columns = features['selected_columns']
    all_x, all_y, all_pixels, all_ids = [], [], [], []
    for index, path in enumerate(sorted((base / 'features').glob('shard_*.npz'))):
        assert sha(path) == features['feature_pack_sha256'][index]
        with np.load(path) as shard:
            all_x.append(feature_matrix(shard, schema, columns['e69']))
            all_y.append(shard['y'])
            all_pixels.append(shard['pixel_sha256'])
            all_ids.extend(shard['ids'])
    positions = {name: [columns['e69'].index(n) for n in columns[name]] for name in ('q28','q49','e69')}
    x = np.concatenate(all_x)
    pixels = np.concatenate(all_pixels)
    split = np.load(base / 'split.npz')
    original = np.load(archive / 'predictions.npz')
    labels = np.load(archive / 'targets.npz')
    ids = labels['ids']
    data = [json.loads(line) for line in (base / 'evaluation_join.jsonl').open()]
    for index in [all_ids, original['ids'], split['ids'], [r['id'] for r in data]]:
        np.testing.assert_array_equal(ids, index)
    roads = np.array([r['link'] for r in data])
    strata = np.array([r['stratum'] for r in data])
    truth = np.column_stack([np.concatenate(all_y), labels['near_fn'] | labels['near_fp'],
                             labels['far_error'], labels['off_fp']])
    cut = np.array([.5, .7, .7, .6])[original['groups']]
    audit, critical = labels['audit'], labels['critical']
    outputs = {'joint69': np.full((len(ids),2),np.nan), 'split49_69':np.full((len(ids),2),np.nan)}
    checks = []
    for fold in range(5):
        test = split['fold'] == fold
        fit = split[f'fit{fold}'] & ~np.isin(pixels,pixels[test | split[f'cal{fold}']])
        cal = split[f'cal{fold}'] & ~np.isin(pixels,pixels[test])
        eligible = np.flatnonzero(fit & labels['valid'])
        unique = eligible[np.unique(pixels[eligible],return_index=True)[1]]
        train = choose(unique, roads, strata, 1400, 260512 + fold)
        fixed = metrics['folds']['joint28'][fold]
        train_sha = hashlib.sha256(ids[train].tobytes()).hexdigest()
        assert fixed['fold'] == fold and train_sha == fixed['train_ids_sha']
        gp_path = archive / fixed['weights']
        assert sha(gp_path) == fixed['sha256']
        baseline = SpatialQualityGP.load(gp_path)
        x28 = x[:,positions['q28']]
        check = baseline.predict_mean(x28[test])
        ref = baseline.predict_mean(x28[cal])[:,1:] @ WEIGHTS
        np.testing.assert_allclose(check[:,0].clip(0,1),original['joint28_quality'][test],atol=1e-12,rtol=0)
        np.testing.assert_allclose(percentile(check[:,1:] @ WEIGHTS,ref),original['joint28_review'][test],atol=1e-12,rtol=0)
        row = {'fold':fold, 'fit_ids_sha256':train_sha, 'models':{}}
        for variant, key, tasks in [('joint69','e69',[0,1,2,3]),
                                    ('split49_69','q49',[0]), ('split49_69','e69',[1,2,3])]:
            inputs = x[:,positions[key]]
            trials = []
            for length, noise in [(2.8,.05),(1.4,.10),(4.,.02)]:
                model = SpatialQualityGP(length_multiplier=length, noise_variance=noise,
                                         task_correlation=.5 if len(tasks)==4 else 0.)
                model.fit(inputs[train], truth[train][:,tasks])
                c = model.predict_mean(inputs[cal])
                road_mae = 0.
                if 0 in tasks:
                    err = np.abs(c[:,0].clip(0,1)-truth[cal,0])
                    road_mae = np.mean([err[roads[cal]==road].mean() for road in np.unique(roads[cal])])
                priority = c[:,-3:] @ WEIGHTS if 1 in tasks else None
                ap = average_precision_score(critical[cal][audit[cal]],priority[audit[cal]]) if 1 in tasks else 0.
                trials.append((model, priority, road_mae, -ap))
            objectives = np.array([(t[2],t[3]) for t in trials])
            if len(tasks)==4:
                ranks = objectives.argsort(0,kind='stable').argsort(0)
                ix = np.lexsort((objectives[:,1],objectives[:,0],ranks.sum(1)))[0]
            else:
                ix = objectives[:,0 if tasks==[0] else 1].argmin()
            model, reference = trials[ix][:2]
            val = model.predict_mean(inputs[test])
            if 0 in tasks:
                outputs[variant][test,0] = val[:,0].clip(0,1)
            if 1 in tasks:
                outputs[variant][test,1] = percentile(val[:,-3:] @ WEIGHTS,reference)
            row['models'][variant+'_'+key] = [model.length_multiplier,model.noise_variance]
        checks.append(row)
        print('Verified original scores and completed fold',fold,flush=True)
    for name in metrics['models']:
        outputs[name] = np.column_stack((original[name+'_quality'],original[name+'_review']))
    results = {}
    for name, scores in outputs.items():
        assert np.isfinite(scores).all()
        q, priority = scores.T
        selected = top(ids, priority, q < cut)
        assert selected.sum() == 4096
        results[name] = dict(mae=float(np.mean(abs(q-truth[:,0]))),ap=float(average_precision_score(critical[audit],priority[audit])),
            important_found=int(critical[selected].sum()),night_normal_selected=int((selected & labels['night'] & labels['normal']).sum()),
            near_error_found=int(truth[selected,1].sum()),far_error_found=int(truth[selected,2].sum()),upper_hood_fp_found=int(truth[selected,3].sum()))
        if name in metrics['models']:
            saved=metrics['models'][name]
            for new,old in [(results[name]['mae'],saved['mae']),(results[name]['ap'],saved['AP_known']),
                            (results[name]['important_found'],saved['budgets']['new']['selected']['critical_found'])]:
                np.testing.assert_allclose(new,old,rtol=0,atol=1e-12)
    print(json.dumps(results,indent=2),flush=True)
    receipt=dict(scope='Post-hoc, pre-correction development data. No use of running corrected rounds, confirmation roads or time sequences. Extra GP heads use original m-v6, not the r4 checkpoint.', rows=len(ids), road_count=len(set(roads)), known_critical=int(critical.sum()),budget=4096,
                 new_comparisons=['joint69','split49_69'], original_reproduced=['joint28','split28_49','joint49','joint57'],
                 controls='Same cached features, fold membership, 1400 training IDs per fold, calibration rows, kernel search, appearance cutoffs, percentile ranking and labeling budget.',
                 source_sha256={str(p.relative_to(base)):sha(p) for p in (archive/'predictions.npz',archive/'targets.npz',archive/'metrics.json',base/'nonjunction_cycle/compare_cycle.py',base/'split.npz',base/'gp_report.json')},
                 folds=checks,results=results)
    (dest/'comparison.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

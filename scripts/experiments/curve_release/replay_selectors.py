"""Replay all 15 published estimators on frozen new-drive features using one CPU.

Run at repository root with PYTHONPATH=src. The two release ZIPs are verified
against the repository checksum list before loading the fitted scikit-learn objects.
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
LOCK = ROOT/'scripts/experiments/three_round_corrected_20261207/locked'
SUMS = ROOT/'docs/experiments/controlled-202612/independent-SHA256SUMS.txt'


def checked(folder, name):
    digests = {n:h for h,n in (line.split('  ',1) for line in SUMS.read_text().splitlines())}
    path = folder/name
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digests[name]:
            raise ValueError(f'Unexpected release asset: {name}')
    return ZipFile(path)


def replay(folder, count, collection):
    policy = json.loads((LOCK/'experiment.json').read_text())['policy']
    weights = np.asarray(policy['weights_near_far_upper_hood'])
    appearance = json.loads((LOCK/'appearance-model.json').read_text())['fitted']
    with checked(folder,'independent-evidence.zip') as ev, checked(folder,'independent-selectors.zip') as models:
        prefix = collection+'/features/'
        features = {key:[] for key in ('ids','x','env')}
        for name in sorted(n for n in ev.namelist() if n.startswith(prefix) and n.endswith('.npz')):
            with np.load(BytesIO(ev.read(name))) as z:
                for key in features:
                    features[key].append(z[key])
        feat = {k:np.concatenate(v) for k,v in features.items()}
        with np.load(BytesIO(ev.read(collection+'/selection/scores.npz'))) as scores:
            np.testing.assert_array_equal(feat['ids'], scores['ids'])
            for fold in range(5):
                indices = np.flatnonzero(scores['fold']==fold)[:count]
                if not len(indices):
                    raise ValueError('No inputs for fold')
                env = appearance[fold]
                clusters, dist = assignment(descriptors(feat['env'][indices],raw_columns('photometric8'),'photometric8'),
                                            env['mean'],env['scale'],env['centers'])
                group = np.where(dist > np.asarray(env['limits'])[clusters],3,np.array([0,0,1,2,2])[clusters])
                np.testing.assert_array_equal(group,scores['group'][indices])
                path = f'selectors/fold{fold}/'
                for arm in ('OLS','RF','GP'):
                    if arm=='GP':
                        model = SpatialQualityGP.load(BytesIO(models.read(path+'GP.npz')))
                        pred = model.predict_mean(feat['x'][indices])
                    else:
                        model = joblib.load(BytesIO(models.read(path+arm+'.joblib')))
                        if arm == 'RF':
                            model.n_jobs = 1
                        pred = model.predict(feat['x'][indices])
                    ref = np.sort(np.load(BytesIO(models.read(path+arm+'_ref.npy'))))
                    raw = pred[:,1:] @ weights
                    priority = (np.searchsorted(ref,raw,'left')+np.searchsorted(ref,raw,'right'))/(2*len(ref))
                    actual = np.column_stack([np.clip(pred[:,0],0,1),pred[:,1:],priority])
                    np.testing.assert_allclose(actual, scores[arm][indices], rtol=0, atol=1e-8)
                print(f'Fold {fold}: {len(indices)} frames, environment group and three estimators verified.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('downloads',type=Path)
    p.add_argument('--per-fold',type=int,default=12)
    p.add_argument('--collection',choices=('round2','round3'),default='round2')
    args=p.parse_args()
    if args.per_fold<1:
        p.error('--per-fold must be positive')
    replay(args.downloads,args.per_fold,args.collection)

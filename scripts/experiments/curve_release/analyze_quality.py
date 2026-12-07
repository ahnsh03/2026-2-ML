"""Recompute CURVE's frame-level IoU evidence from the two published ZIP files (CPU only)."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr

ARMS = ('Fold median', 'OLS', 'RF', 'GP')


def save(path, records):
    with path.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def analyze(evidence_path, selectors_path, source_path, output):
    with source_path.open(newline='') as stream:
        ledger = {(r['round'], r['arm']):r for r in csv.DictReader(stream)}
    combined = []
    with ZipFile(evidence_path) as evidence, ZipFile(selectors_path) as selectors:
        for n in (1, 2, 3):
            k = f'round{n}'
            prefix = f'{k}/selection/'
            with np.load(BytesIO(evidence.read(prefix+'scores.npz'))) as pred, np.load(BytesIO(evidence.read(prefix+'corrected_targets.npz'))) as targets:
                ids = targets['ids']
                truth = targets['y'][:, 0]
                folds = pred['fold']
                np.testing.assert_array_equal(pred['ids'], ids)
                if n == 1:
                    labels = dict(zip(ids, truth))
                    fold_by_id = dict(zip(ids, folds))
                    medians = []
                    for fold in range(5):
                        fit = json.loads(selectors.read(f'selectors/fold{fold}/fit_ids.json'))
                        if len(set(fit)) != 1400 or any(fold_by_id[key] == fold for key in fit):
                            raise ValueError('Unexpected geographic fitting membership')
                        values = np.array([labels[key] for key in fit])
                        if not np.isfinite(values).all():
                            raise ValueError('Undefined quality among fit labels')
                        medians.append(float(np.median(values)))
                valid = np.isfinite(truth)
                scores = {'Fold median':np.array(medians)[folds][valid]}
                for arm in ARMS[1:]:
                    scores[arm] = pred[arm][valid, 0]
                    np.testing.assert_allclose(np.abs(scores[arm]-truth[valid]).mean(), float(ledger[k,arm]['quality_MAE']), atol=1e-12, rtol=0)
                combined.append((k, truth[valid], scores))
    # Pool only the two new sessions for the diagnostic figure and tolerance counts.
    new_truth = np.concatenate([truth for _,truth,_ in combined[1:]])
    new_scores = {arm:np.concatenate([s[arm] for _,_,s in combined[1:]]) for arm in ARMS}
    results = []
    for k,truth,scores in combined + [('new_sessions',new_truth,new_scores)]:
        for arm, est in scores.items():
            err = np.abs(est-truth)
            results.append(dict(collection=k,method=arm,defined_frames=len(err),
                                mae=f'{err.mean():.12f}',p90_absolute_error=f'{np.quantile(err,.9):.12f}',
                                within_0_10=int((err<=.1).sum()),spearman=f'{spearmanr(est,truth).statistic:.9f}',
                                mean_estimated=f'{est.mean():.9f}',mean_measured=f'{truth.mean():.9f}'))
    counts,edges,_ = np.histogram2d(new_scores['GP'],new_truth,bins=32,range=[[0,1],[0,1]])
    if int(counts.sum()) != len(new_truth):
        raise ValueError('Measured or estimated IoU outside unit interval')
    bins = [dict(estimate_bin=i,measured_bin=j,frames=int(counts[i,j]))
            for i,j in np.argwhere(counts>0)]
    output.mkdir(parents=True,exist_ok=True)
    save(output/'quality-diagnostics.csv', results)
    save(output/'quality-density.csv', bins)


def summarize_roads(evidence_path, protocol_path, output):
    """Preserve within-road pairing across the two new drives."""
    sums = {}
    with ZipFile(evidence_path) as evidence, ZipFile(protocol_path) as protocol:
        for k in ('round2','round3'):
            with protocol.open('locked/'+k+'.jsonl') as stream:
                membership = {r['sample_id']:r['site'] for line in stream for r in [json.loads(line)]}
            prefix = k+'/selection/'
            with np.load(BytesIO(evidence.read(prefix+'scores.npz'))) as predictions, np.load(BytesIO(evidence.read(prefix+'corrected_targets.npz'))) as target:
                ids = predictions['ids']
                np.testing.assert_array_equal(ids,target['ids'])
                if set(membership) != set(ids):
                    raise ValueError('Candidate IDs differ from the locked road manifest')
                roads = np.array([membership[i] for i in ids])
                truth = target['y'][:,0]
                errors = np.column_stack([np.abs(predictions[a][:,0]-truth) for a in ARMS[1:]])
                for road in sorted(set(roads)):
                    use = (roads==road) & np.isfinite(truth)
                    sums[k,road] = (int(use.sum()), errors[use].sum(axis=0))
    streets = sorted(road for k,road in sums if k=='round2')
    if set(streets) != {road for k,road in sums if k=='round3'}:
        raise ValueError('Sessions cover different road networks')
    for road in streets:
        n2, e2 = sums['round2',road]
        n3, e3 = sums['round3',road]
        sums['new_sessions',road] = (n2+n3,e2+e3)
    records = []
    for k in ('round2','round3','new_sessions'):
        for road in streets:
            n,err = sums[k,road]
            records.append(dict(collection=k,road=road,frames=n,
                                **{a+'_mae':f'{e/n:.12f}' for a,e in zip(ARMS[1:],err)}))
    save(output/'quality-by-road.csv',records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('evidence','selectors','selection-csv','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--protocol',type=Path,help='Optional independent-protocol.zip for the paired road analysis')
    args=parser.parse_args()
    analyze(args.evidence,args.selectors,args.selection_csv,args.out)
    if args.protocol:
        summarize_roads(args.evidence,args.protocol,args.out)

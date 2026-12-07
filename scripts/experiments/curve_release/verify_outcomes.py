"""Recover review yield and 432-cell test IoU from the downloadable per-frame study data."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

BASE = Path(__file__).resolve().parents[3]
DATA = BASE/'sites/curve/dist/results/independent'
ARMS = ('Random','OLS','RF','GP')


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def panel_layout(protocol):
    raw = protocol.read('locked/confirmation.jsonl')
    metadata = [json.loads(line) for line in raw.splitlines() if line]
    ids = np.array([r['sample_id'] for r in metadata])
    cells = [(r['site'], int(r['weather']), int(r['hour'])) for r in metadata]
    index = {cell:n for n,cell in enumerate(sorted(set(cells)))}
    groups = np.array([index[cell] for cell in cells])
    if len(set(ids))!=2160 or len(index)!=432 or not np.all(np.bincount(groups)==5):
        raise ValueError('Unexpected test road–weather–hour layout')
    return ids, groups, hashlib.sha256(raw).hexdigest()


def macro_iou(archive, prefix, layout, checkpoint):
    ids, groups, manifest = layout
    with np.load(BytesIO(archive.read(prefix+'/confirmation.npz'))) as z:
        if str(z['manifest'])!=manifest or str(z['checkpoint'])!=checkpoint:
            raise ValueError('Test panel or checkpoint identity differs')
        np.testing.assert_array_equal(z['ids'], ids)
        # First add the pixel counts of the five frames within each cell.
        counts = np.asarray(z['counts'], dtype=np.int64)
        grouped = np.zeros((432,3),dtype=np.int64)
        np.add.at(grouped,groups,counts)
        union = grouped.sum(axis=1)
        if np.any(union<=0):
            raise ValueError('Undefined test-cell IoU')
        return np.mean(grouped[:,0]/union)


def independent(evidence, layout):
    review = {(r['round'],r['arm']):r for r in rows(DATA/'selection.csv')}
    scores = {(r['round'],r['arm']):r for r in rows(DATA/'perception.csv') if r['step']=='18000'}
    for k in ('round1','round2','round3'):
        prefix=k+'/selection/'
        with np.load(BytesIO(evidence.read(prefix+'corrected_targets.npz'))) as gt:
            ids, critical = gt['ids'], gt['critical']
            for a in ARMS:
                r=review[k,a]
                selected_bytes=evidence.read(prefix+a+'.json')
                if hashlib.sha256(selected_bytes).hexdigest()!=r['selection_file_sha']:
                    raise ValueError('Published selection digest mismatch')
                selected=json.loads(selected_bytes)['ids']
                mask=np.isin(ids,selected)
                if (len(set(selected))!=4096 or int(mask.sum())!=4096 or
                        int(critical[mask].sum())!=int(r['critical_found']) or
                        int(critical.sum())!=int(r['critical_total'])):
                    raise ValueError(f'Review counts differ for {k}/{a}')
                score=scores[k,a]
                measured=macro_iou(evidence,f'evaluation/{k}/{a}/18000',layout,score['checkpoint_sha256'])
                np.testing.assert_allclose(measured,float(score['confirmation_cell_macro']),atol=1e-12,rtol=0)
                print(f'{k:6} {a:6} {critical[mask].sum():4}/4096 review errors; test IoU {measured:.6f}')


def cumulative(folder, evidence, layout):
    published = rows(DATA/'cumulative-endpoints.csv')
    for row in published:
        n,arm=int(row['round']),row['arm']
        if n<=1:
            prefix='evaluation/parent/m-v6/0' if n==0 else f'evaluation/round1/{arm}/18000'
            value=macro_iou(evidence,prefix,layout,row['checkpoint_sha256'])
        else:
            with ZipFile(folder/f'cumulative-round{n}-{arm.lower()}.zip') as pack:
                value=macro_iou(pack,f'round{n}/{arm}/evaluation',layout,row['checkpoint_sha256'])
        np.testing.assert_allclose(value,float(row['test_iou']),atol=1e-12,rtol=0)
        print(f'Cumulative stage {n} {arm:6} {value:.6f}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('downloads',type=Path)
    p.add_argument('--cumulative',action='store_true',help='Also verify the cumulative release in the same directory')
    args=p.parse_args()
    with ZipFile(args.downloads/'independent-protocol.zip') as protocol, ZipFile(args.downloads/'independent-evidence.zip') as evidence:
        layout=panel_layout(protocol)
        independent(evidence,layout)
        if args.cumulative:
            cumulative(args.downloads,evidence,layout)

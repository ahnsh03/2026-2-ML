"""Reproduce the two post-selection audits without training or scoring a new model.

Reads the cumulative-evidence.zip release artifact. Each method has a different
parent lane model, so its candidate errors are compared to that parent's labels.
"""
import argparse
import csv
from io import BytesIO
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def analyze(archive_path, output):
    records=[]
    with ZipFile(archive_path) as archive:
        for k in ('round2','round3'):
            root=f'post_selection_audit/{k}/'
            embargo=json.loads(archive.read(root+'embargo_release.json'))
            report=json.loads(archive.read(root+'report.json'))['arms']
            files=sorted(n for n in archive.namelist() if n.startswith(root) and n.endswith('.npz'))
            truth = {a:[] for a in report}
            flagged = {a:[] for a in report}
            ids=[]
            for n in files:
                with np.load(BytesIO(archive.read(n))) as z:
                    ids.extend(z['ids'])
                    for a in report:
                        truth[a].append(z[a+'_y'][:,0])
                        flagged[a].append(z[a+'_critical'])
            ids=np.array(ids)
            if len(set(ids))!=len(ids):
                raise ValueError('Duplicate candidate ID in audit')
            for a,ref in report.items():
                prefix=f'{k}/{a}/'
                selected_bytes=archive.read(prefix+'selected.json')
                selected=json.loads(selected_bytes)
                parent=selected['parent']
                if (hashlib.sha256(selected_bytes).hexdigest()!=embargo['selected_sha256'][a]
                        or parent!=embargo['parent'][a] or ref['parent']!=parent):
                    raise ValueError('Selection list was not sealed for this parent')
                keep=np.isin(ids,selected['ids'])
                critical=np.concatenate(flagged[a])
                found=int(critical[keep].sum())
                if keep.sum()!=4096 or found!=ref['found'] or int(critical.sum())!=ref['total']:
                    raise ValueError('Critical-frame yield differs from the post-selection audit')
                result=dict(round=k,method=a,parent_sha256=parent,candidates=len(ids),reviewed=int(keep.sum()),
                            confirmed_errors=found,all_parent_errors=int(critical.sum()),
                            recall=f"{ref['recall']:.9f}",yield_of_review=f"{ref['precision']:.9f}",
                            defined_frames='',mae='',within_0_10='',mean_estimated='',mean_measured='')
                if a!='Random':
                    scores=archive.read(prefix+'scores.npz')
                    if hashlib.sha256(scores).hexdigest()!=selected['scores']:
                        raise ValueError('Scores differ from the selection list')
                    with np.load(BytesIO(scores)) as z:
                        np.testing.assert_array_equal(z['ids'],ids)
                        if str(z['parent'])!=parent:
                            raise ValueError('Prediction has a different parent')
                        y=np.concatenate(truth[a])
                        defined=np.isfinite(y)
                        est=z['pred'][defined,0]
                        y=y[defined]
                        error=np.abs(est-y)
                        np.testing.assert_allclose(error.mean(),ref['quality_mae'],atol=1e-12,rtol=0)
                        result.update(defined_frames=len(y),mae=f'{error.mean():.12f}',within_0_10=int((error<=.1).sum()),
                                      mean_estimated=f'{est.mean():.9f}',mean_measured=f'{y.mean():.9f}')
                records.append(result)
    with output.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    analyze(args.evidence,args.output)

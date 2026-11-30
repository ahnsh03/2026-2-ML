"""Materialize an explicitly declared capture-batch subset of fitting rows only."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','index','schema','allowed-sites','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--target-pack',type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve source-domain fitting comparisons')
    receipt=json.loads(a.pack.with_suffix('.json').read_text())
    if receipt['sha256']!=sha256_file(a.pack)or receipt['schema_sha256']!=sha256_file(a.schema):
        raise ValueError('source fitting pack/schema changed')
    with np.load(a.pack,allow_pickle=False)as z:d={k:z[k]for k in z.files}
    require_fitting_population(d['ids'].tolist(),a.index,receipt)
    rows=json.loads(a.index.read_text())['quality_fit']['rows'];allowed=json.loads(a.allowed_sites.read_text())
    available={r['site']for r in rows}
    if not allowed or len(set(allowed))!=len(allowed)or not set(allowed).issubset(available):
        raise ValueError('explicit existing fitting-site membership required')
    keep=np.array([r['site']in allowed for r in rows]);selected=[r for r,k in zip(rows,keep)if k]
    if any(v.ndim<1 or len(v)!=len(rows)for v in d.values()):raise ValueError('all source arrays must be row aligned')
    a.output.mkdir(parents=True);shutil.copyfile(a.schema,a.output/'schema.json')
    index=a.output/'index.json';index.write_text(json.dumps(dict(quality_fit=dict(simulator_release='Declared recent26.R1 fitting batches',rows=selected)),indent=2)+'\n')
    pack=a.output/'quality_fit.npz';np.savez_compressed(pack,**{k:v[keep]for k,v in d.items()})
    new=dict(receipt,sha256=sha256_file(pack),index_sha256=sha256_file(index),schema_sha256=sha256_file(a.output/'schema.json'),
        n=int(keep.sum()),role='quality_fit',parent_feature_pack_sha256=sha256_file(a.pack),parent_index_sha256=sha256_file(a.index),
        allowed_sites_sha256=sha256_file(a.allowed_sites),source_sha256=sha256_file(Path(__file__)),
        selection='Explicit current capture-batch fitting site IDs; no GT/score-based selection',held_out_rows_added=0)
    pack.with_suffix('.json').write_text(json.dumps(new,indent=2)+'\n')
    if a.target_pack:
        tr=json.loads(a.target_pack.with_suffix('.json').read_text())
        if tr['sha256']!=sha256_file(a.target_pack):raise ValueError('target source changed')
        with np.load(a.target_pack,allow_pickle=False)as z:t={k:z[k]for k in z.files}
        for key in ['ids','input_pixel_sha256','counts']:
            if not np.array_equal(d[key],t[key]):raise ValueError('target source membership or pixels differ')
        target=a.output/'targets.npz';np.savez_compressed(target,**{k:v[keep]for k,v in t.items()})
        target.with_suffix('.json').write_text(json.dumps(dict(tr,sha256=sha256_file(target),index_sha256=sha256_file(index),
            parent_target_sha256=sha256_file(a.target_pack),source_sha256=sha256_file(Path(__file__))),indent=2)+'\n')
    require_fitting_population(d['ids'][keep].tolist(),index,new)
    print('FITTING DOMAIN SUBSET',int(keep.sum()),'of',len(rows),'rows; zero held-out additions',flush=True)


if __name__=='__main__':main()

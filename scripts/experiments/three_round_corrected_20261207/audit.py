"""Cross-check regenerated lanes and visibility statistics against independent baseline receipts."""
import json
from pathlib import Path
import numpy as np
from preflight import STUDY as S, PILOT, CORR, sha, save, rows
D=Path('/mnt/d/MORAI-Experiments/runs')
RUN=D/'three-round-corrected-20261207'
def main():
    out=S/'results';out.mkdir(exist_ok=True)
    dest=RUN/'evaluation/parent/m-v6/0'
    v=np.load(dest/'general_validation.npz')
    old=json.loads((D/'balanced-general-road-20261205/validation/m-v6.json').read_text())
    np.testing.assert_array_equal(v['ids'],[r['rgb'] for r in old['rows']])
    np.testing.assert_array_equal(v['counts'],[r['lane'] for r in old['rows']])
    r=np.load(dest/'mv6_val.npz');ref=rows(D/'pilot-20480-20261205/revalidation/training/parent/retention/per_frame.jsonl')
    np.testing.assert_array_equal(r['ids'],[x['sample_id'] for x in ref])
    diff=r['counts']-np.array([x['counts']['lane'] for x in ref])
    np.testing.assert_array_equal(diff.sum(0),[0,0,0])
    save(out/'baseline_parity.json',dict(general_front_1260_exact=True,retention_1404_aggregate_exact=True,retention_rows_with_any_rounding_difference=int(np.any(diff,axis=1).sum()),retention_largest_count_difference=int(abs(diff).max()),retention_note='Current batch 8 softmax+argmax FP32; historical batch 4 direct argmax. Same archived GT, aggregate TP/FP/FN.',source_parent=sha(dest/'summary.json')))
    ft=RUN/'round1/features'
    if not (ft/'complete.json').is_file():return
    ov={r['sample_id'] for r in rows(CORR/'overrides.jsonl')}
    results=dict(total=0,unchanged_semantic=0,corrected_semantic=0,corrected_count_changes=0,corrected_raw_changes=0,corrected_visibility_changes=0)
    gtarea=0
    for i in range(20):
        p=PILOT/f'features/shard_{i:02d}.npz';v=PILOT/f'visibility/shard_{i:02d}.npz'
        assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        assert sha(v)==json.loads(v.with_suffix('.json').read_text())['sha256']
        with np.load(p) as z,np.load(v) as vis:
            old=z['counts'].sum(1)
            for j in range(4):
                subset=slice(256*j,256*(j+1))
                with np.load(ft/f'{i*1024+j*256:05d}.npz') as new:
                    ids=new['ids'];np.testing.assert_array_equal(ids,z['ids'][subset])
                    c=np.isin(ids,sorted(ov));a=new['counts'];b=old[subset]
                    results['total']+=len(c);results['unchanged_semantic']+=int((~c).sum());results['corrected_semantic']+=int(c.sum());results['corrected_count_changes']+=int((a[c]!=b[c]).any(axis=1).sum())
                    np.testing.assert_array_equal(a[~c],b[~c])
                    # Reclassification can only add white lane GT and preserve predicted area.
                    np.testing.assert_array_equal(a[:,0]+a[:,1],b[:,0]+b[:,1])
                    extra=(a[:,0]+a[:,2])-(b[:,0]+b[:,2]);assert np.all(extra>=0);gtarea+=int(extra.sum())
                    for kind,oldkey,slug in [('raw','stats_r1','corrected_raw_changes'),('visible','stats_coherent_contrast02_band16_r1','corrected_visibility_changes')]:
                        actual=new[kind];prior=vis[oldkey][subset]
                        np.testing.assert_array_equal(actual[~c],prior[~c]);results[slug]+=int((actual[c]!=prior[c]).any(axis=(1,2)).sum())
    assert (results['total'],results['corrected_semantic'])==(20480,1988)
    results['additional_640x360_lane_pixels']=gtarea
    save(out/'corrected_targets_parity.json',results)
if __name__=='__main__':main()

"""Evaluate every saved model on the same view-specific GT and provenance-checked image tensors."""
import sys,time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from common.bridge import load_target_model
from four_group_support import labels
from job import *
from extract import deterministic,stats,atomic_npz

SETS=('general_validation','confirmation','mv6_val')
def measure(k,weights,checkpoint_hash,target,ref_rows):
    dest=target/(k+'.npz')
    if dest.exists():
        with np.load(dest) as p:
            assert str(p['checkpoint'])==checkpoint_hash and str(p['manifest'])==sha(L/(k+'.jsonl'))
            np.testing.assert_array_equal(p['ids'],[r['sample_id'] for r in ref_rows])
        return
    inputs=ROOT/'eval_inputs'/k
    receipt=json.loads((inputs/'complete.json').read_text())
    assert receipt['manifest']==sha(L/(k+'.jsonl'))
    ids=[];all_counts=[];raws=[];cohs=[]
    with torch.inference_mode(),ThreadPoolExecutor(3) as pool:
        for name,expected in sorted(receipt['shards'].items()):
            path=inputs/name;assert sha(path)==expected
            with np.load(path) as z:
                ids.extend(z['ids'].tolist());arr=z['x'];gt=np.unpackbits(z['gt'],axis=-1).astype(bool)
                support=np.unpackbits(z['valid' if k=='mv6_val' else 'visible'],axis=-1).astype(bool)
            for i in range(0,len(arr),8):
                x=torch.from_numpy(np.ascontiguousarray(arr[i:i+8].transpose(0,3,1,2))).float().mul_(1/255.)
                _,logit=weights.model(x.to('cuda'));pr=logit.float().softmax(1).argmax(1).cpu().numpy()
                pr=(pr==1)|(pr==2);g=gt[i:i+8];s=support[i:i+8]
                if k=='mv6_val':
                    all_counts.extend(np.stack([(pr&g&s).sum((1,2)),(pr&~g&s).sum((1,2)),(~pr&g&s).sum((1,2))],axis=1))
                else:
                    for raw,vis,counts in pool.map(stats,pr[:,12:372],g,s):
                        raws.append(raw);cohs.append(vis);all_counts.append(counts)
    np.testing.assert_array_equal(ids,[r['sample_id'] for r in ref_rows])
    fields=dict(ids=ids,counts=np.array(all_counts),checkpoint=checkpoint_hash,manifest=receipt['manifest'])
    if raws:fields.update(raw=np.array(raws),visible=np.array(cohs))
    atomic_npz(dest,**fields)
def ratio(counts):
    c=counts.sum(0)
    return float(c[0]/c.sum()) if c.sum() else None
def summarize(k,path,batch):
    with np.load(path) as a:
        c=a['counts'];whole=ratio(c);u=c.sum(1);d=u>0
        out=dict(rows=len(c),pooled_iou=whole,mean_defined_iou=float((c[d,0]/u[d]).mean()),defined=int(d.sum()),counts=c.sum(0).tolist())
        if k=='mv6_val':
            out['by_view']={v:ratio(c[[r['view']==v for r in batch]]) for v in ['front','left','right']}
            return out
        targets=labels(a['visible'],a['raw'],200,100)
        out['critical_error_rate']=float(targets['critical'].mean())
        out['near_fn_rate']=float(targets['near_fn'].mean());out['near_fp_rate']=float(targets['near_fp'].mean())
    cells=defaultdict(list)
    for i,r in enumerate(batch):cells[r['site'],r['weather'],r['hour']].append(i)
    assert all(len(v)==5 for v in cells.values())
    table=[dict(site=s,weather=int(w),hour=int(h),rows=len(v),iou=ratio(c[v])) for (s,w,h),v in sorted(cells.items())]
    assert all(v['iou'] is not None for v in table)
    out['cell_macro_iou']=float(np.mean([r['iou'] for r in table]));out['cells']=table
    for dim in ('site','weather','hour'):
        out['by_'+dim]={str(key):float(np.mean([r['iou'] for r in table if r[dim]==key])) for key in sorted({r[dim] for r in table})}
    if k=='general_validation':
        panels={r['sample_id']:r['panel'] for r in rows(Path('/archive/releases/ml-general-road-validation-v1/manifest.jsonl'))}
        for panel in ('development','confirmation','clock'):
            vals=[ratio(c[v]) for v in cells.values() if panels[batch[v[0]]['sample_id']]==panel]
            out[panel+'_macro']=float(np.mean(vals))
    return out
def evaluate(k,arm,step,ref):
    is_parent=k=='parent'
    out=ROOT/'evaluation'/k/arm/str(step);out.mkdir(parents=True,exist_ok=True)
    mod=ROOT/k/arm/'model'
    ck=F0 if is_parent else (mod/'checkpoint.pt' if step==18000 else mod/'milestones/step_010000.pt')
    ident=sha(ck)
    sig=json.loads((L/'experiment.json').read_text())
    if is_parent:assert ident==sig['parent_sha256']
    else:
        run=json.loads((mod/'run.json').read_text());assert sha(mod/'run.json')==(mod/'_SUCCESS').read_text().strip()
        assert run['initial_checkpoint_sha256']==sig['parent_sha256'] and run['artifact_sha256'][str(ck.relative_to(mod))]==ident
        training={r['pixel_sha256'] for r in json.loads((mod/'training_membership.json').read_text())}
        assert all(training.isdisjoint(r.get('expected_pixel_sha256',r.get('pixel_sha256')) for r in rs) for rs in ref.values())
    if (out/'summary.json').is_file():
        summary=json.loads((out/'summary.json').read_text());assert summary['checkpoint_sha256']==ident
        for cohort in SETS:assert sha(out/(cohort+'.npz'))==summary['sets'][cohort]['frames_sha256']
        return
    model=load_target_model(ck,'cuda',weights='ema' if is_parent else 'model');model.model.eval()
    summary=dict(round=k,arm=arm,step=step,parent=sig['parent_sha256'],checkpoint_sha256=ident,sets={})
    for cohort in SETS:
        measure(cohort,model,ident,out,ref[cohort])
        data=out/(cohort+'.npz');res=summarize(cohort,data,ref[cohort])
        summary['sets'][cohort]=dict(**res,frames_sha256=sha(data),manifest_sha256=sha(L/(cohort+'.jsonl')))
    save(out/'summary.json',summary);print('evaluated',k,arm,step,flush=True)
def main():
    deterministic()
    for k in SETS:
        while not (ROOT/'eval_inputs'/k/'complete.json').is_file():time.sleep(10)
    ref={k:protected_rows(k) for k in SETS}
    evaluate('parent','m-v6',0,ref)
    for k in ('round1','round2','round3'):
        for arm in ARM:
            while not (ROOT/k/arm/'model/_SUCCESS').is_file():time.sleep(15)
            for step in [10000,18000]:evaluate(k,arm,step,ref)
if __name__=='__main__':main()

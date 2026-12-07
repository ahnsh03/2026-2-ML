"""Post-selection parent-specific error assessment. The selector cannot read these outputs."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch
from common_run import *
from extract import deterministic,read_native,stats,load_target_model,atomic_npz
from select_arms import truth,W
def audit(k):
    deterministic()
    while not all(chosen(k,a).with_suffix('.sha256').is_file() for a in ARM):time.sleep(15)
    selections={a:selection(k,a) for a in ARM}
    dest=B/'post_selection_audit'/k;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'report.json').exists():return
    records=protected_rows(k);blind=B/'rgb_only'/k
    root_receipt=json.loads((blind/'complete.json').read_text());model=load_target_model(parent(k,'Random')/'checkpoint.pt','cuda',weights='model');model.model.eval()
    receipts={a:sha(chosen(k,a)) for a in ARM}
    save(dest/'embargo_release.json',dict(selected_sha256=receipts,parent={a:v['parent'] for a,v in selections.items()},rule='All four selection lists already committed; no post-selection result is an input to a selector or trainer.'))
    with ThreadPoolExecutor(5) as readers,ThreadPoolExecutor(4) as workers,torch.inference_mode():
        for name,dg in sorted(root_receipt['shards'].items()):
            shard=dest/name
            if shard.is_file():continue
            n=int(Path(name).stem);rs=records[n:n+64];ids=[r['sample_id'] for r in rs]
            remote=blind/name;assert sha(remote)==dg
            with np.load(remote) as z:
                np.testing.assert_array_equal(z['ids'],ids);x=z['x']
            items=list(readers.map(read_native,rs))
            preds=[]
            for i in range(0,len(x),8):
                inp=torch.from_numpy(x[i:i+8]).float().mul_(1/255.)
                _,mark=model.model(inp.cuda())
                pr=mark.float().softmax(1).argmax(1)[:,12:372].cpu().numpy()
                preds.extend((pr==1)|(pr==2))
            results=dict(ids=ids)
            for a in ARM:
                if a!='Random':
                    with np.load(folder(k,a)/'candidate'/name) as z:
                        assert str(z['parent'])==selections[a]['parent'];np.testing.assert_array_equal(z['ids'],ids)
                        preds=np.unpackbits(z['pred'],axis=2).astype(bool)
                values=list(workers.map(stats,preds,[v[3] for v in items],[v[4] for v in items]))
                raw,visible,counts=map(np.stack,zip(*values))
                y,valid,t=truth(dict(raw=raw,visible=visible,counts=counts))
                results[a+'_critical']=t['critical'];results[a+'_unresolved']=t['unresolved'];results[a+'_y']=y
            atomic_npz(shard,**results)
    result={}
    ids=np.asarray([r['sample_id'] for r in records])
    for a in ARM:
        cc=[];yy=[]
        for p in sorted(dest.glob('*.npz')):
            with np.load(p) as z:
                cc.extend(z[a+'_critical']);yy.append(z[a+'_y'])
        c=np.asarray(cc);y=np.concatenate(yy);mask=np.isin(ids,selections[a]['ids']);assert mask.sum()==4096 and c.shape==mask.shape
        rec=dict(selected=4096,found=int(c[mask].sum()),total=int(c.sum()),precision=float(c[mask].mean()),recall=float(c[mask].sum()/c.sum()),parent=selections[a]['parent'],list_sha256=receipts[a])
        if a!='Random':
            with np.load(folder(k,a)/'scores.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);defined=np.isfinite(y[:,0]);rec['quality_mae']=float(abs(z['pred'][defined,0]-y[defined,0]).mean())
        result[a]=rec
    save(dest/'report.json',dict(round=k,arms=result,scope='different parent errors per arm; common fixed-test perception metrics are comparable'))
    print('post-selection GT audit complete',k)
if __name__=='__main__':
    for k in sys.argv[1:]:audit(k)

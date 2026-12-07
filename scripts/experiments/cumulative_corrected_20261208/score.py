"""Parent-specific, geography-separated calibration with strictly earlier admissions only."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
import cv2,joblib,numpy as np,torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common_run import *
from pack import RGB,DYNAMIC,STATIC
from extract import (deterministic,read_native,stats,load_target_model,PROFILE,COL,ENV,
                     reduce_heads,extract_selected_features,atomic_npz,letterbox_bgr)
from select_arms import truth,W,CUT,mean,SpatialQualityGP,assignment,descriptors,choose,percentile
from quality_estimation.perception_identity import identity_from_adaptation
DUMMY=np.zeros((720,1280,3),np.uint8)
_,GEOM=letterbox_bgr(DUMMY)
def tensors(model,images):
    dev=torch.from_numpy(np.stack(images)).cuda()
    with torch.inference_mode():
        drive,mark=model.model(dev)
        p=mark.float().softmax(1)
        pred=p.argmax(1)[:,12:372].cpu().numpy()
        return drive.argmax(1).cpu().numpy(),p.cpu().numpy(),(pred==1)|(pred==2)
def dynamic(inp):
    drive,prob=inp
    return extract_selected_features(DUMMY,reduce_heads(drive,prob,GEOM),PROFILE,DYNAMIC,marking_probability=prob)
def history(k,a,model,ident):
    r=historical(k,a);dest=folder(k,a)/'history';dest.mkdir(parents=True,exist_ok=True)
    collected={}
    with ThreadPoolExecutor(5) as readers,ThreadPoolExecutor(4) as workers:
        for start in range(0,len(r),128):
            f=dest/f'{start:05d}.npz'
            if not f.exists():
                output=[]
                for j in range(start,min(start+128,len(r)),8):
                    batch=r[j:j+8];items=list(readers.map(read_native,batch));dd,pp,pred=tensors(model,[v[0] for v in items])
                    def one(args):
                        frame,dr,prob,pr=args
                        _,geom,rgb,gt,vis=frame
                        xx=extract_selected_features(rgb,reduce_heads(dr,prob,geom),PROFILE,COL,marking_probability=prob)
                        return (xx,*stats(pr,gt,vis))
                    output.extend(workers.map(one,zip(items,dd,pp,pred)))
                x,raw,visible,counts=map(np.stack,zip(*output))
                atomic_npz(f,ids=[v['sample_id'] for v in r[start:start+128]],parent=ident,x=x,raw=raw,visible=visible,counts=counts)
            with np.load(f) as z:
                assert str(z['parent'])==ident
                for key in ('ids','x','raw','visible','counts'):collected.setdefault(key,[]).append(z[key])
    z={key:np.concatenate(ls) for key,ls in collected.items()}
    np.testing.assert_array_equal(z['ids'],[v['sample_id'] for v in r])
    return r,z
def fit(k,a,model,ident):
    r,z=history(k,a,model,ident);y,valid,_=truth(z)
    fold=np.array([v['fold'] for v in r]);link=np.array([v['site'] for v in r]);strat=np.array([v['stratum'] for v in r])
    prior=json.loads((Path('/pilot')/'nonjunction_cycle/gp/metrics.json').read_text())['folds']['joint28']
    models=[];records=[]
    for f in range(5):
        base=folder(k,a)/'selector'/f'fold{f}';base.mkdir(parents=True,exist_ok=True)
        cal=fold==(f+1)%5
        idx=choose(np.flatnonzero((fold!=f)&~cal&valid),link,strat,1400,260512+f)
        assert len(idx)>0 and cal.any() and set(link[idx]).isdisjoint(link[cal]) and set(link[idx]).isdisjoint(link[fold==f])
        if a=='GP':
            q=prior[f];m=SpatialQualityGP(length_multiplier=q['length'],noise_variance=q['noise'],task_correlation=.5).fit(z['x'][idx],y[idx]);m.feature_names_=np.asarray(COL);m.checkpoint_sha256_=ident
            m.save(base/'model.npz')
        else:
            m=make_pipeline(StandardScaler(),LinearRegression()) if a=='OLS' else RandomForestRegressor(n_estimators=300,min_samples_leaf=4,max_features=1.,random_state=20261205,n_jobs=3)
            m.fit(z['x'][idx],y[idx]);joblib.dump(m,base/'model.joblib',compress=3)
        ref=np.sort(mean(m,a,z['x'][cal])[:,1:]@W)
        np.save(base/'ref.npy',ref)
        save(base/'membership.json',dict(fit=z['ids'][idx].tolist(),calibration=z['ids'][cal].tolist(),target_parent=ident))
        records.append(dict(fold=f,fit=len(idx),cal=int(cal.sum()),membership=sha(base/'membership.json'),model=sha(base/('model.npz' if a=='GP' else 'model.joblib')),reference=sha(base/'ref.npy')))
        models.append((m,ref))
    save(folder(k,a)/'selector/receipt.json',dict(calibration_only_from_previously_selected=True,parent=ident,columns=COL,folds=records))
    return models
def score(k,a):
    if chosen(k,a).with_suffix('.sha256').exists():selection(k,a);return
    deterministic();par=parent(k,a);ident=identity_from_adaptation(par)['checkpoint_sha256']
    assert json.loads((par/'run.json').read_text())['arm']==a
    model=load_target_model(par/'checkpoint.pt','cuda',weights='model');model.model.eval()
    dest=folder(k,a)/'candidate';dest.mkdir(parents=True,exist_ok=True)
    models=fit(k,a,model,ident)
    cache=B/'rgb_only'/k
    while not (cache/'complete.json').exists():time.sleep(3)
    receipt=json.loads((cache/'complete.json').read_text());assert receipt['columns']==STATIC and sha(cache/'blind.jsonl')==receipt['blind']
    blind=rows(cache/'blind.jsonl')
    envspec=next(row['fitted'] for row in json.loads(Path('/pilot/environment_extended/environment.json').read_text())['rows'] if row['variant']=='refitted_photometric8_k5_s301202')
    xx=[];ee=[];ids=[]
    with ThreadPoolExecutor(4) as worker:
        for filename,digest in sorted(receipt['shards'].items()):
            path=cache/filename;out=dest/filename
            if not out.exists():
                assert sha(path)==digest
                with np.load(path) as z:
                    images=z['x'];sc=z['static'];keys=z['ids']
                vals=[];masks=[]
                for i in range(0,len(images),8):
                    dd,pp,pred=tensors(model,images[i:i+8].astype('float32')*np.float32(1/255))
                    vals.extend(worker.map(dynamic,zip(dd,pp)));masks.extend(np.packbits(pred,axis=2))
                v=np.column_stack([sc[:,[STATIC.index(n) for n in RGB]],np.stack(vals)])
                e=sc[:,[STATIC.index(n) for n in ENV]]
                atomic_npz(out,ids=keys,x=v,env=e,pred=np.stack(masks),parent=ident,input_hash=digest)
            with np.load(out) as s:
                assert str(s['parent'])==ident and str(s['input_hash'])==digest
                xx.append(s['x']);ee.append(s['env']);ids.extend(s['ids'].tolist())
    x=np.concatenate(xx);env=np.concatenate(ee);ids=np.asarray(ids)
    np.testing.assert_array_equal(ids,[v['sample_id'] for v in blind])
    assert x.shape==(len(ids),28)
    folds=np.asarray([v['fold'] for v in blind]);preds=np.empty((len(x),5));groups=np.empty(len(x),int);sd=np.full(len(x),np.nan)
    for f,(m,ref) in enumerate(models):
        idx=folds==f;spec=envspec[f]
        centers,dist=assignment(descriptors(env[idx],ENV,'photometric8'),spec['mean'],spec['scale'],spec['centers'])
        groups[idx]=np.where(dist>np.asarray(spec['limits'])[centers],3,np.asarray([0,0,1,2,2])[centers])
        pred=mean(m,a,x[idx])
        if a=='GP':
            mm,cov=m.predict(x[idx],observation=False);np.testing.assert_allclose(mm,pred,atol=1e-7)
            sd[idx]=np.sqrt(np.maximum(cov[:,0,0],0))
        preds[idx]=np.column_stack((pred[:,0].clip(0,1),pred[:,1:],percentile(pred[:,1:]@W,ref)))
    assert np.isfinite(preds).all()
    scores=folder(k,a)/'scores.npz';atomic_npz(scores,ids=ids,pred=preds,group=groups,fold=folds,gp_epistemic=sd,parent=ident)
    eligible=preds[:,0]<CUT[groups];ok=np.flatnonzero(eligible);no=np.flatnonzero(~eligible)
    ranked=ok[np.lexsort((ids[ok],-preds[ok,4]))]
    gap=max(0,4096-len(ranked))
    if gap:
        back=no[np.lexsort((ids[no],preds[no,0]-CUT[groups[no]]))]
        ranked=np.concatenate((ranked,back[:gap]))
    freeze(k,a,ids[ranked[:4096]].tolist(),eligible=int(eligible.sum()),backfilled=gap,scores=sha(scores),calibration=sha(folder(k,a)/'selector/receipt.json'))
    print(k,a,'selection sealed',flush=True)
if __name__=='__main__':score(*sys.argv[1:])

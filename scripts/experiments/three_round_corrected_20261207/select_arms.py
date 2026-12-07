"""Matched geographic cross-fitting on corrected pilot targets and frozen transfer to new drives."""
from collections import Counter
import sys
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.compact_environment import assignment,descriptors,raw_columns
from compare_gp import choose,percentile
from four_group_support import labels,band_counts
from job import *

POL=json.loads((L/'experiment.json').read_text())['policy']
W=np.array(POL['weights_near_far_upper_hood'])
CUT=np.array([POL['environment_iou_gates'][g] for g in ('0+1','2','3+4','OOD')])
MODELS=ROOT/'selectors'
def read_pack(k,keys):
    dest=ROOT/k/'features'
    info=json.loads((dest/'complete.json').read_text())
    batch=protected_rows(k)
    assert info['manifest']==sha(L/(k+'.jsonl'))
    arrays={key:[] for key in keys}
    for name,digest in sorted(info['shards'].items()):
        path=dest/name
        assert sha(path)==digest
        with np.load(path) as z:
            for key in keys:arrays[key].append(z[key])
    arrays={key:np.concatenate(val) for key,val in arrays.items()}
    np.testing.assert_array_equal(arrays['ids'],[r['sample_id'] for r in batch])
    return batch,arrays
def truth(pack):
    v,raw=pack['visible'],pack['raw']
    tar=labels(v,raw,200,100)
    y=np.column_stack((np.divide(pack['counts'][:,0],pack['counts'].sum(1),out=np.full(len(v),np.nan),where=pack['counts'].sum(1)>0),tar['near_fn']|tar['near_fp'],tar['far_error'],tar['off_fp']))
    valid=np.isfinite(y).all(1)
    for band in ('near','far'):
        g,_,p,h=band_counts(v,band);full=band_counts(raw,band)[0]
        valid&=(full<50)|(g>=200)|((p>=50)&(h<.8*p))
    _,_,p,h=band_counts(raw,'offroad')
    valid&=~((p>=50)&(p<100)&(h<.8*p))
    return y,valid,tar
def mean(m,arm,x):
    return m.predict_mean(x) if arm=='GP' else m.predict(x)
def fit():
    MODELS.mkdir(exist_ok=True)
    if (MODELS/'complete.json').exists():return
    batch,z=read_pack('round1',['ids','x','counts','raw','visible']);y,valid,_=truth(z)
    split=np.load(PILOT/'split.npz');np.testing.assert_array_equal(z['ids'],split['ids'])
    link=np.array([r['site'] for r in batch]);strat=np.array([r['stratum'] for r in batch])
    specs=json.loads((PILOT/'nonjunction_cycle/gp/metrics.json').read_text())['folds']['joint28']
    records=[]
    for f in range(5):
        folder=MODELS/f'fold{f}';folder.mkdir(exist_ok=True);spec=specs[f];test=split['fold']==f
        cal=split[f'cal{f}'];idx=choose(np.flatnonzero(split[f'fit{f}']&valid),link,strat,1400,260512+f)
        assert len(idx)==1400 and set(link[idx]).isdisjoint(link[test]) and set(link[cal]).isdisjoint(link[test])
        identifiers=z['ids'][idx].tolist();save(folder/'fit_ids.json',identifiers);save(folder/'cal_ids.json',z['ids'][cal].tolist())
        for arm in ARM[1:]:
            if arm=='GP':
                model=SpatialQualityGP(length_multiplier=spec['length'],noise_variance=spec['noise'],task_correlation=.5).fit(z['x'][idx],y[idx])
                model.feature_names_=np.asarray(spec['columns']);model.checkpoint_sha256_=sha(F0)
                p=folder/'GP.npz';model.save(p)
            else:
                model=make_pipeline(StandardScaler(),LinearRegression()) if arm=='OLS' else RandomForestRegressor(n_estimators=300,min_samples_leaf=4,max_features=1.,random_state=20261205,n_jobs=3)
                model.fit(z['x'][idx],y[idx]);p=folder/(arm+'.joblib');joblib.dump(model,p,compress=3)
            ref=mean(model,arm,z['x'][cal])[:,1:]@W
            q=folder/(arm+'_ref.npy');np.save(q,np.sort(ref));records.append(dict(fold=f,arm=arm,model=p.name,sha256=sha(p),reference_sha=sha(q),fit=sha(folder/'fit_ids.json'),calibration=sha(folder/'cal_ids.json')))
        print('fitted matched selectors',f,flush=True)
    save(MODELS/'complete.json',dict(fits=records,features=json.loads((ROOT/'round1/features/complete.json').read_text())['columns'],source=sha(ROOT/'round1/features/complete.json')))
def infer(k):
    out=ROOT/k/'selection';out.mkdir(exist_ok=True)
    if (out/'complete.json').is_file():return
    batch,z=read_pack(k,['ids','x','env'])
    folds=np.array([r['fold'] for r in batch])
    envspec=next(v for v in json.loads((PILOT/'environment_extended/environment.json').read_text())['rows'] if v['variant']=='refitted_photometric8_k5_s301202')['fitted']
    group=np.empty(len(batch),int);scores={a:np.full((len(batch),5),np.nan) for a in ARM[1:]}
    gp_sd=np.full(len(batch),np.nan)
    recipes=json.loads((MODELS/'complete.json').read_text())['fits']
    for f in range(5):
        mask=folds==f;folder=MODELS/f'fold{f}'
        if not mask.any():continue
        env=envspec[f];centers,dist=assignment(descriptors(z['env'][mask],raw_columns('photometric8'),'photometric8'),env['mean'],env['scale'],env['centers'])
        group[mask]=np.where(dist>np.asarray(env['limits'])[centers],3,np.asarray([0,0,1,2,2])[centers])
        for arm in ARM[1:]:
            rec=next(r for r in recipes if (r['fold'],r['arm'])==(f,arm))
            assert sha(folder/rec['model'])==rec['sha256'] and sha(folder/(arm+'_ref.npy'))==rec['reference_sha']
            model=SpatialQualityGP.load(folder/rec['model']) if arm=='GP' else joblib.load(folder/rec['model'])
            pred=mean(model,arm,z['x'][mask]);ref=np.load(folder/(arm+'_ref.npy'))
            if arm=='GP':
                m,cov=model.predict(z['x'][mask],observation=False)
                np.testing.assert_allclose(m,pred,atol=1e-7)
                gp_sd[mask]=np.sqrt(np.maximum(0,cov[:,0,0]))
            scores[arm][mask]=np.column_stack((pred[:,0].clip(0,1),pred[:,1:],percentile(pred[:,1:]@W,ref)))
    if k=='round1':
        e=np.load(PILOT/'environment_extended/assignments.npz');name='refitted_photometric8_k5_s301202'
        np.testing.assert_array_equal(group,np.where(e[name+'_ood'],3,np.array([0,0,1,2,2])[e[name]]))
    np.savez_compressed(out/'scores.npz',ids=z['ids'],fold=folds,group=group,gp_quality_epistemic_sd=gp_sd,**scores)
    choices={}
    for arm in ARM:
        if arm=='Random':
            ids=random_ids(k);shortfall=None;eligible=None
        else:
            a=scores[arm];assert np.isfinite(a).all()
            passes=a[:,0]<CUT[group];candidate=np.flatnonzero(passes);rejected=np.flatnonzero(~passes)
            ordered=candidate[np.lexsort((z['ids'][candidate],-a[candidate,4]))]
            shortfall=max(0,4096-len(ordered))
            if shortfall:
                back=rejected[np.lexsort((z['ids'][rejected],a[rejected,0]-CUT[group[rejected]]))]
                ordered=np.concatenate((ordered,back[:shortfall]))
            ids=z['ids'][ordered[:4096]].tolist();eligible=int(passes.sum())
        assert len(set(ids))==4096
        choices[arm]=set(ids);save(out/(arm+'.json'),dict(ids=ids,eligible=eligible,backfilled=shortfall))
    # Only after membership is frozen may corrected candidate GT be joined for recovery metrics.
    _,targetpack=read_pack(k,['ids','counts','raw','visible']);y,valid,t=truth(targetpack)
    np.savez_compressed(out/'corrected_targets.npz',ids=z['ids'],y=y,fit_eligible=valid,**t)
    summaries={}
    for arm,ids in choices.items():
        take=np.isin(z['ids'],sorted(ids));n=int(take.sum())
        critical=t['critical'];audit=~t['unresolved']
        error=(y[:,1:]@W)
        d=dict(rows=n,critical_total=int(critical.sum()),critical_found=int(critical[take].sum()),recall=float(critical[take].sum()/critical.sum()),precision=float(critical[take].mean()),weighted_recall=float(error[take].sum()/error.sum()),unresolved_selected=int(t['unresolved'][take].sum()),strata=dict(Counter(r['stratum'] for r,v in zip(batch,take) if v)),groups=dict(Counter(str(i) for i in group[take])),ids_sha256=sha(out/(arm+'.json')))
        if arm!='Random':
            pred=scores[arm];defined=np.isfinite(y[:,0]);d['quality_mae']=float(abs(pred[defined,0]-y[defined,0]).mean());d['critical_AP_known']=float(average_precision_score(critical[audit],pred[audit,4]))
        summaries[arm]=d
    save(out/'complete.json',dict(rows=len(batch),arms=summaries,pairwise_overlap={a+' vs '+b:len(choices[a]&choices[b]) for i,a in enumerate(ARM) for b in ARM[:i]},predictions_sha=sha(out/'scores.npz'),targets_sha=sha(out/'corrected_targets.npz'),gp_uncertainty='retained diagnostic only; posterior mean ranks admissions'))
if __name__=='__main__':
    for k in sys.argv[1:]:
        while not (ROOT/k/'features/complete.json').exists():time.sleep(20)
        fit();infer(k);print('selection complete',k,flush=True)

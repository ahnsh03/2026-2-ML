"""Opened-development study of GT-acquisition value, with held-out roads.

Selection uses GP covariance and optional RGB-inferred marking support, never
candidate GT. Only after selection are labels used to condition the GP. This
is an exact fixed-hyperparameter update, not a perception-network update.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.support_aware_review import SupportAwareReview


def load(path):
    with np.load(path)as z:return {k:z[k]for k in z.files}


def information_batch(covariance,pool,budget,noise,weights=None,conditional=True):
    pool=np.asarray(pool,int);c=covariance[np.ix_(pool,pool)].copy()
    available=np.ones(len(pool),bool);picked=[]
    weight=np.ones(len(pool))if weights is None else np.asarray(weights)[pool]
    for _ in range(budget):
        score=.5*np.log1p(np.maximum(np.diag(c),0)/noise)*weight
        score[~available]=-np.inf;k=int(np.argmax(score));picked.append(int(pool[k]));available[k]=False
        if conditional:c-=np.outer(c[:,k],c[k,:])/(c[k,k]+noise)
    return np.array(picked,int)


def conditioned_mean(mean,covariance,selected,quality,eligible,noise):
    selected=np.asarray(selected,int);usable=selected[eligible[selected]]
    if not len(usable):return np.clip(mean,0,1),0
    residual=quality[usable]-mean[usable]
    alpha=np.linalg.solve(covariance[np.ix_(usable,usable)]+noise*np.eye(len(usable)),residual)
    updated=mean+covariance[:,usable]@alpha
    return np.clip(updated,0,1),len(usable)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','dev-pack','schema','dev-predictions','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--labels-per-fold',type=int,default=12);p.add_argument('--random-trials',type=int,default=100)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve acquisition results')
    data=load(a.dev_pack);saved=load(a.dev_predictions);schema=json.loads(a.schema.read_text())
    if data['ids'].tolist()!=saved['ids'].tolist():raise ValueError('development IDs differ')
    model=SupportAwareReview(a.bundle)
    if model.kind!='GP':raise ValueError('quality-GP acquisition needs a GP')
    x=feature_matrix(data,schema,model.quality_columns)
    raw,_=model.model.predict(x,observation=False);mean=raw[:,0]
    if not np.allclose(np.clip(mean,0,1),saved['estimated_iou'],atol=1e-9,rtol=0):
        raise ValueError('cached development predictions do not match this model')
    covariance=model.model.posterior_covariance(x)
    noise=float(model.model.noise_variance*model.model.y_scale_[0]**2)
    targets=support_aware_targets(data['counts']);quality=targets['whole_frame_iou']
    eligible=np.isfinite(quality)&(targets['whole_gt_pixels']>=50)
    support=np.clip(saved['expected_near_marking_score'],0,1)
    folds=[]
    for road in sorted(np.unique(data['site'])):
        evaluation=(data['site']==road)&eligible
        pool=np.flatnonzero(data['site']!=road)
        if not evaluation.any():continue
        if not 0<a.labels_per_fold<len(pool):raise ValueError('label budget differs')
        base=float(np.mean(np.abs(np.clip(mean[evaluation],0,1)-quality[evaluation])))
        methods={
            'pointwise_variance':information_batch(covariance,pool,a.labels_per_fold,noise,conditional=False),
            'conditional_information':information_batch(covariance,pool,a.labels_per_fold,noise),
            'supported_conditional_information':information_batch(covariance,pool,a.labels_per_fold,noise,weights=support),
        }
        rng=np.random.default_rng(301129)
        for i in range(a.random_trials):methods['random_'+str(i)]=rng.choice(pool,a.labels_per_fold,replace=False)
        records={}
        for name,selected in methods.items():
            updated,usable=conditioned_mean(mean,covariance,selected,quality,eligible,noise)
            records[name]=dict(labels_requested=len(selected),usable_quality_labels=usable,
                base_held_road_mae=base,updated_held_road_mae=float(np.mean(np.abs(updated[evaluation]-quality[evaluation]))),
                requested_label_mean_abs_prediction_error=float(np.mean(np.abs(np.clip(mean[selected[eligible[selected]]],0,1)-quality[selected[eligible[selected]]])))if usable else None,
                selected_ID_sha256=__import__('hashlib').sha256('\n'.join(data['ids'][selected]).encode()).hexdigest())
        random=[v for k,v in records.items()if k.startswith('random_')]
        random_summary={key:float(np.mean([v[key]for v in random if v[key]is not None]))for key in random[0]if key!='selected_ID_sha256'}
        folds.append(dict(held_road=str(road),evaluation_rows=int(evaluation.sum()),label_pool_rows=len(pool),
            methods={k:v for k,v in records.items()if not k.startswith('random_')},random_mean=random_summary,
            random_updated_mae_std=float(np.std([v['updated_held_road_mae']for v in random]))))
    summary={name:dict(mean_updated_road_mae=float(np.mean([f['methods'][name]['updated_held_road_mae']for f in folds])),
                      mean_usable_labels=float(np.mean([f['methods'][name]['usable_quality_labels']for f in folds])))for name in methods if not name.startswith('random_')}
    summary['random_mean']=dict(mean_updated_road_mae=float(np.mean([f['random_mean']['updated_held_road_mae']for f in folds])),
        mean_usable_labels=float(np.mean([f['random_mean']['usable_quality_labels']for f in folds])))
    report=dict(version='GP-label-acquisition-development-1',rows=len(x),eligible_quality_rows=int(eligible.sum()),
        baseline_road_macro_mae=float(np.mean([f['methods']['conditional_information']['base_held_road_mae']for f in folds])),
        labels_per_fold=a.labels_per_fold,random_trials=a.random_trials,folds=folds,summary=summary,
        perception_identity=model.identity,bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        dev_pack_sha256=sha256_file(a.dev_pack),dev_predictions_sha256=sha256_file(a.dev_predictions),
        implementation_sha256=sha256_file(Path(__file__)),
        selection_uses_GT=False,conditioning_uses_acquired_GT=True,perception_network_updated=False,
        scope='Explicitly reopened latest development. Leave-one-road label acquisition diagnostic on one map; frozen-hyperparameter GP update. Pending labels are not available online. No new independent-test claim.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(baseline=report['baseline_road_macro_mae'],summary=summary),allow_nan=False),flush=True)


if __name__=='__main__':main()

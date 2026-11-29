#!/usr/bin/env python3
"""Paired RF baseline/photo12/e-means/KMeans study; never changes runtime artifacts."""
import argparse
from datetime import datetime,timezone
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shlex
import shutil
import sys
import time

import joblib
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans,kmeans_plusplus
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.rf_environment import align_histograms,photo12,cluster_features,balanced_brier
from quality_estimation.scene_environment import PHOTO_COLUMNS,photo_summary
from quality_estimation.support_review_selection import select_supported_review


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def load_pack(path,*,labels=False):
    with np.load(path,allow_pickle=False)as z:
        return {k:z[k]for k in z.files if labels or k not in ['counts','y','gt_region_pixels']}


def select(ids,score,seed,window):
    choices=[];details=[];previous=0
    for start in range(0,len(ids),window or len(ids)):
        end=min(start+(window or len(ids)),len(ids))
        cumulative=int(np.ceil(end*.1));budget=cumulative-previous;previous=cumulative
        index,_,detail=select_supported_review(ids[start:end],score[start:end],np.zeros(end-start),
            np.zeros(end-start,int),budget,audit_fraction=.1,seed=seed+start)
        choices.extend((index+start).tolist());details.append(dict(start=start,end=end,budget=budget,**detail))
    return np.asarray(choices,int),details


def evaluate(prediction,selected,data,target):
    error=target['error_targets'];near=target['near']['error'];utility=target['review_utility']
    mask=np.zeros(len(near),bool);mask[selected]=True
    sites=data['site']
    def recall(values,where):
        denominator=float(values[where].sum())
        return float(values[where&mask].sum()/denominator)if denominator else None
    by_site={str(g):dict(rows=int((sites==g).sum()),near_errors=int(near[sites==g].sum()),
        found=int((near&mask&(sites==g)).sum()),near_recall=recall(near,sites==g),
        utility_recall=recall(utility,sites==g))for g in np.unique(sites)}
    def macro(key):
        values=[v[key]for v in by_site.values()if v[key]is not None]
        return float(np.mean(values))if values else None
    return dict(rows=len(near),selected=len(selected),near_errors=int(near.sum()),near_found=int(near[selected].sum()),
        near_recall=recall(near,np.ones(len(near),bool)),near_macro_recall=macro('near_recall'),
        utility_recall=recall(utility,np.ones(len(near),bool)),utility_macro_recall=macro('utility_recall'),
        balanced_brier=balanced_brier(error,prediction),
        near_auc=float(roc_auc_score(near,prediction[:,0]))if near.any()and not near.all()else None,
        by_site=by_site)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--confirmation',type=Path,required=True)
    parser.add_argument('--base-bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();schema=read(a.inputs/'schema.json');manifest=read(a.base_bundle/'bundle_manifest.json')
    columns=manifest['error_columns'];assert len(columns)==49
    paths={'fit':a.inputs/'quality_fit.npz','development':a.inputs/'development.npz','confirmation':a.confirmation}
    for path in paths.values():
        receipt=read(path.with_suffix('.json'))
        if receipt['sha256']!=sha(path)or receipt['schema_sha256']!=sha(a.inputs/'schema.json'):
            raise ValueError('input pack/schema hash differs')
        if receipt['perception_identity']!=manifest['perception_identity']:
            raise ValueError('input perception identity differs')
        if receipt.get('rgb_input_transform',{'kind':'native'})!={'kind':'native'}:
            raise ValueError('this frozen research protocol requires native RGB inputs')
    # Non-training count arrays are not accessed until all scores/selections have been frozen.
    packs={name:load_pack(path,labels=name=='fit')for name,path in paths.items()}
    for name,data in packs.items():
        if len(set(data['ids'].tolist()))!=len(data['ids'])or len(set(data['pixel_sha256'].tolist()))!=len(data['ids']):
            raise ValueError('duplicate sample IDs or decoded pixels within role')
    audit={}
    for left,right in [('fit','development'),('fit','confirmation'),('development','confirmation')]:
        for field in ['ids','pixel_sha256']:
            if set(packs[left][field])&set(packs[right][field]):
                raise ValueError('cross-role ID/pixel overlap')
        audit[left+'__'+right]=dict(id_overlap=0,pixel_overlap=0,
            minimum_position_distance_m=float(cKDTree(packs[left]['xy']).query(packs[right]['xy'])[0].min()))
    hist={};hist_columns=None
    for name in packs:
        filename=('fit'if name=='fit'else name)+'_histograms.npz'
        with np.load(a.inputs/filename)as z:
            if hist_columns is None:hist_columns=z['columns'].tolist()
            if z['columns'].tolist()!=hist_columns:raise ValueError('RGB histogram columns differ')
            hist[name]=align_histograms(packs[name]['ids'],z['ids'],z['X'])
    assert len(hist_columns)==400
    train=packs['fit'];train_target=support_aware_targets(train['counts'])
    photo={name:photo_summary(data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]])for name,data in packs.items()}
    scaler=StandardScaler().fit(photo['fit'])
    strata=np.array([str(tuple(v))for v in np.floor(train['xy']/50).astype(int)])
    folds=[];fold_records=[]
    for tr,va in GroupKFold(3).split(train['xy'],groups=strata):
        distance=cKDTree(train['xy'][va]).query(train['xy'][tr])[0];tr=tr[distance>=25]
        if len(tr)<100:raise ValueError('insufficient buffered context fitting rows')
        folds.append((tr,va));fold_records.append(dict(train=tr.tolist(),validation=va.tolist()))
    protocol=dict(version='rf-environment-ablation-1',created_utc=datetime.now(timezone.utc).isoformat(),
        scope='New feature-ablation experiment on historical r2 native packs; not latest JPEG90 runtime evaluation or new untouched confirmation.',
        rows={name:len(p['ids'])for name,p in packs.items()},base_columns=columns,perception_identity=manifest['perception_identity'],
        rgb_encoding='native',seeds=[281128,281129,281130],cluster_k=16,emeans_nepochs=20,
        kmeans_max_iter=20,kmeans_n_init=1,cluster_initialization='same kmeans++ centers per paired seed',
        arms=['baseline','photo12','emeans','kmeans'],cluster_features='16 one-hot cluster indicators plus16 Euclidean distances',
        rf_parameters=dict(n_estimators=160,max_depth=12,min_samples_leaf=3,max_features=24,n_jobs=1),
        max_features_reason='Same absolute24 candidate inputs per split; avoids increasing RF split search as feature count grows.',
        classifier_parameters=dict(n_estimators=160,max_depth=16,min_samples_leaf=2,max_features=.5,class_weight='balanced_subsample',random_state=281128,n_jobs=1),
        classifier_training='Train-only25m-buffered50m-block3fold cross-fit weather/presence; full training classifier for external transforms.',
        validation_role='No CV model selection or hyperparameter tuning; already inspected development334 and confirmation590 are diagnostics.',
        primary_metric='weighted balanced Brier of near/far/offroad error heads; report recall at fixed10% budget too',
        review=dict(weights=[1.,.25,.5],budget=.1,audit_fraction=.1,grouping='global',modes=['global','window100']),
        role_audit=audit,input_sha256={str(path):sha(path)for path in list(paths.values())+[a.inputs/'schema.json']+
          [a.inputs/(name+'_histograms.npz')for name in ['fit','development','confirmation']]},
        reference_columns_sha256=sha(a.base_bundle/'bundle_manifest.json'),
        libraries={n:importlib.metadata.version(n)for n in ['numpy','scipy','scikit-learn','faiss-cpu','joblib']},
        no_runtime_changes=True,no_post_evaluation_selection=True)
    save(out/'protocol.json',protocol);save(out/'context_folds.json',fold_records)
    source=Path(__file__).resolve();(out/'source').mkdir();shutil.copy2(source,out/'source'/source.name)
    import quality_estimation.rf_environment as helper
    shutil.copy2(helper.__file__,out/'source'/Path(helper.__file__).name)
    (out/'command.txt').write_text(shlex.join(sys.argv)+'\n')
    classifiers={};prob={name:{}for name in packs};began=time.perf_counter()
    targets=dict(weather=train['weather'].astype(int),presence=(train_target['near']['gt_pixels']>=50).astype(int))
    for name,y in targets.items():
        classes=list(range(6 if name=='weather'else 2));oof=np.zeros((len(y),len(classes)));assigned=np.zeros(len(y),int)
        for tr,va in folds:
            fitted=RandomForestClassifier(**protocol['classifier_parameters']).fit(hist['fit'][tr],y[tr])
            if fitted.classes_.tolist()!=classes:raise ValueError('missing context class in cross-fit fold')
            oof[va]=fitted.predict_proba(hist['fit'][va]);assigned[va]+=1
        if not np.all(assigned==1):raise ValueError('each fit row needs exactly one held-out context prediction')
        full=RandomForestClassifier(**protocol['classifier_parameters']).fit(hist['fit'],y)
        classifiers[name]=full;prob['fit'][name]=oof
        for cohort in ['development','confirmation']:prob[cohort][name]=full.predict_proba(hist[cohort])
    embedding={name:photo12(prob[name]['weather'],prob[name]['presence'],photo[name],scaler.mean_,scaler.scale_)for name in packs}
    context_seconds=time.perf_counter()-began
    joblib.dump(dict(classifiers=classifiers,photo_scaler=scaler,columns=hist_columns),out/'context_models.joblib')
    np.savez_compressed(out/'cross_fitted_context.npz',ids=train['ids'],photo12=embedding['fit'],
                        weather=prob['fit']['weather'],presence=prob['fit']['presence'])
    base={name:feature_matrix(data,schema,columns)for name,data in packs.items()}
    active=np.flatnonzero(embedding['fit'].var(0)>1e-12);xx=np.ascontiguousarray(embedding['fit'][:,active])
    fitted_models={};records=[];frozen=[];assignments={'emeans':[],'kmeans':[]};timing=[]
    (out/'models').mkdir();(out/'predictions').mkdir();(out/'clusters').mkdir()
    for seed in protocol['seeds']:
        centers0=kmeans_plusplus(xx,16,random_state=seed)[0]
        views={name:dict(baseline=base[name],photo12=np.c_[base[name],embedding[name]])for name in packs}
        for method in ['emeans','kmeans']:
            began=time.perf_counter()
            if method=='emeans':centers=NumpyEmeans(xx.shape[1],16,nepochs=20,seed=seed).train(xx,init_centroids=centers0.copy())[0]
            else:centers=KMeans(16,init=centers0.copy(),n_init=1,max_iter=20,random_state=seed).fit(xx).cluster_centers_
            seconds=time.perf_counter()-began
            for name in packs:
                extra,labels=cluster_features(embedding[name],centers,active);views[name][method]=np.c_[base[name],extra]
                if name=='fit':assignments[method].append(labels)
            np.savez_compressed(out/'clusters'/f'{method}_{seed}.npz',centers=centers,active=active,initial_centers=centers0)
            timing.append(dict(seed=seed,method=method,cluster_fit_seconds=seconds))
        for arm in protocol['arms']:
            began=time.perf_counter()
            models=[RandomForestRegressor(**protocol['rf_parameters'],random_state=seed).fit(views['fit'][arm],train_target['error_targets'][:,j])for j in range(3)]
            fit_seconds=time.perf_counter()-began;path=out/'models'/f'{arm}_{seed}.joblib'
            joblib.dump(models,path);reloaded=joblib.load(path)
            predict_start=time.perf_counter()
            for cohort in ['development','confirmation']:
                prediction=np.column_stack([m.predict(views[cohort][arm])for m in models])
                np.testing.assert_array_equal(prediction,np.column_stack([m.predict(views[cohort][arm])for m in reloaded]))
                score=prediction@np.array([1.,.25,.5]);ids=packs[cohort]['ids']
                np.savez_compressed(out/'predictions'/f'{arm}_{seed}_{cohort}.npz',ids=ids,predictions=prediction,score=score)
                for mode,window in [('global',None),('window100',100)]:
                    selected,details=select(ids,score,seed,window)
                    frozen.append(dict(arm=arm,seed=seed,cohort=cohort,mode=mode,selected=selected.tolist(),
                                       selected_ids=ids[selected].tolist(),details=details))
            timing.append(dict(seed=seed,arm=arm,dimensions=views['fit'][arm].shape[1],
                               rf_fit_seconds=fit_seconds,predict_and_reload_check_seconds=time.perf_counter()-predict_start))
            print('FROZEN',arm,seed,'dimensions',views['fit'][arm].shape[1],'fit_seconds',round(fit_seconds,3),flush=True)
    save(out/'selections_frozen.json',dict(protocol_sha256=sha(out/'protocol.json'),selections=frozen,
        prediction_sha256={p.name:sha(p)for p in sorted((out/'predictions').glob('*.npz'))},
        labels_used_for_selection=False,not_a_new_blind_test=True))
    freeze_hash=sha(out/'selections_frozen.json')
    # Only now access evaluation GT counts. Choices, representations and model settings are fixed.
    evaluation_targets={}
    for cohort in ['development','confirmation']:
        with np.load(paths[cohort])as z:evaluation_targets[cohort]=support_aware_targets(z['counts'])
    for row in frozen:
        cohort=row['cohort']
        with np.load(out/'predictions'/f"{row['arm']}_{row['seed']}_{cohort}.npz")as z:prediction=z['predictions']
        records.append(dict(arm=row['arm'],seed=row['seed'],cohort=cohort,mode=row['mode'],
                            **evaluate(prediction,np.asarray(row['selected']),packs[cohort],evaluation_targets[cohort])))
    aggregate=[]
    keys=['balanced_brier','near_auc','near_found','near_recall','near_macro_recall','utility_recall','utility_macro_recall']
    for cohort in ['development','confirmation']:
        for mode in ['global','window100']:
            for arm in protocol['arms']:
                subset=[v for v in records if v['cohort']==cohort and v['mode']==mode and v['arm']==arm]
                result=dict(cohort=cohort,mode=mode,arm=arm,rows=subset[0]['rows'],selected=subset[0]['selected'],near_errors=subset[0]['near_errors'])
                for key in keys:
                    values=[v[key]for v in subset if v[key]is not None]
                    result[key]=float(np.mean(values))if values else None
                    result[key+'_min']=float(np.min(values))if values else None
                    result[key+'_max']=float(np.max(values))if values else None
                aggregate.append(result)
    with (out/'comparison.csv').open('w',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]),lineterminator='\n');writer.writeheader();writer.writerows(aggregate)
    stability={method:float(np.mean([adjusted_rand_score(values[i],values[j])for i,j in [(0,1),(0,2),(1,2)]]))for method,values in assignments.items()}
    assert freeze_hash==sha(out/'selections_frozen.json')
    save(out/'summary.json',dict(status='complete',protocol_sha256=sha(out/'protocol.json'),
        selections_frozen_sha256=freeze_hash,results=records,aggregate=aggregate,timing=timing,
        classifier_and_context_seconds=context_seconds,cluster_seed_ari=stability,
        total_seconds=time.perf_counter()-started,role_audit=audit,
        limitations=['Historical native r2 data, not deployed final-cycle JPEG90 input.',
          'All evaluation cohorts previously inspected; new feature-ablation diagnostics, no untouched test or adoption.',
          'Three seeds are algorithm repetitions, not independent roads.',
          'Cross-fitted training context and full-classifier evaluation context may have distribution shift.',
          'Equal initial centers and20passes/iterations do not imply equal cluster computation.',
          'RF baseline is a controlled refit on current49 column names, not replay of the deployed RF forest.',
          'Same-map correlated observations and historical perception-training exposure remain.']))
    save(out/'artifacts.json',{str(p.relative_to(out)):sha(p)for p in sorted(out.rglob('*'))if p.is_file()})
    (out/'_SUCCESS').write_text(sha(out/'artifacts.json')+'\n')
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()

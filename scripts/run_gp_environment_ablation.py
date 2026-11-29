#!/usr/bin/env python3
"""GP Q/error ablations reusing the exact train-only RF context experiment."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys
import time

import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from quality_estimation.gp_environment import quality_metrics
from quality_estimation.rf_environment import align_histograms,photo12,cluster_features
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import PHOTO_COLUMNS,photo_summary
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.review_targets import support_aware_targets
from run_rf_environment_ablation import read,save,sha,load_pack,select,evaluate


def write_csv(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rf-study',type=Path,required=True)
    p.add_argument('--reference-gp',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--render-only',action='store_true',help='Complete a failed report render from verified frozen metrics; never refit models')
    a=p.parse_args();out=a.output
    if a.render_only:
        if (out/'_SUCCESS').exists():raise ValueError('completed results are immutable')
        protocol=read(out/'protocol.json');summary=read(out/'summary.json')
        if summary['protocol_sha256']!=sha(out/'protocol.json') or summary['selection_sha256']!=sha(out/'selections_frozen.json'):
            raise ValueError('frozen protocol/selections changed')
        for name,digest in read(out/'selections_frozen.json')['prediction_sha256'].items():
            if sha(out/'predictions'/name)!=digest:raise ValueError('frozen prediction changed')
        shutil.copy2(Path(__file__),out/'source'/'render_completion.py')
        (out/'render_command.txt').write_text(shlex.join(sys.argv)+'\n')
        finalize(out,protocol,summary)
        return
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();rf=a.rf_study/'run';inputs=a.rf_study/'inputs'
    if (rf/'_SUCCESS').read_text().strip()!=sha(rf/'artifacts.json'):raise ValueError('RF study is incomplete')
    for name,digest in read(rf/'artifacts.json').items():
        if sha(rf/name)!=digest:raise ValueError('RF context/inputs changed: '+name)
    previous=read(rf/'protocol.json');schema=read(inputs/'schema.json')
    for name,digest in previous['input_sha256'].items():
        if sha(name)!=digest:raise ValueError('RF study input changed: '+name)
    confirmation=next(Path(name)for name in previous['input_sha256']if name.endswith('/confirmation.npz'))
    paths=dict(fit=inputs/'quality_fit.npz',development=inputs/'development.npz',confirmation=confirmation)
    data={name:load_pack(path,labels=name=='fit')for name,path in paths.items()}
    columns=previous['base_columns'];assert len(columns)==49
    targets=support_aware_targets(data['fit']['counts'])
    defined=np.isfinite(targets['whole_frame_iou'])
    reference={name:SpatialQualityGP.load(a.reference_gp/file)for name,file in [('quality','quality_model.npz'),('errors','error_model.npz')]}
    params={name:dict(length_multiplier=m.length_multiplier,noise_variance=m.noise_variance,
                     task_correlation=m.task_correlation,kernel_mode=m.kernel_mode)for name,m in reference.items()}
    if any(v['kernel_mode']!='isotropic'for v in params.values()):raise ValueError('this protocol requires grouped isotropic Matérn3/2')
    base_groups=['rgb'if n in schema['rgb']else'relation'if n in schema['relations']else'prediction'for n in columns]
    # All fitted environmental transforms and every cluster center are frozen RF-study artifacts.
    context=joblib.load(rf/'context_models.joblib');embeddings={}
    with np.load(rf/'cross_fitted_context.npz')as z:
        if z['ids'].tolist()!=data['fit']['ids'].tolist():raise ValueError('context train order differs')
        embeddings['fit']=z['photo12'].copy()
    for cohort in ['development','confirmation']:
        with np.load(inputs/(cohort+'_histograms.npz'))as z:
            if z['columns'].tolist()!=context['columns']:raise ValueError('histogram columns differ')
            h=align_histograms(data[cohort]['ids'],z['ids'],z['X'])
        prob={name:model.predict_proba(h)for name,model in context['classifiers'].items()}
        photo=photo_summary(data[cohort]['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]])
        embeddings[cohort]=photo12(prob['weather'],prob['presence'],photo,
                                   context['photo_scaler'].mean_,context['photo_scaler'].scale_)
    base={cohort:feature_matrix(pack,schema,columns)for cohort,pack in data.items()}
    protocol=dict(version='gp-environment-ablation-1',created_utc=datetime.now(timezone.utc).isoformat(),
        rf_protocol_sha256=sha(rf/'protocol.json'),context_artifacts_sha256=sha(rf/'artifacts.json'),
        rows=previous['rows'],columns=columns,seeds=previous['seeds'],arms=previous['arms'],
        tasks=['quality','errors'],gp_parameters=params,
        reference_model_sha256={name:sha(a.reference_gp/file)for name,file in [('quality','quality_model.npz'),('errors','error_model.npz')]},
        grouping='Base RGB/prediction/relation groups; appended features form one context group. Group-balanced isotropic kernel, no weight tuning.',
        seeds_scope='Baseline/photo12 have one deterministic fit reused for3 selection seeds. Cluster arms use3 frozen paired cluster seeds.',
        intervals='Uncalibrated Gaussian observation mean +/-1.6448536269514722 SD, clipped to[0,1]. Not deployed calibrated envelopes.',
        targets='Q whole-image IoU; separate3-output near/far/offroad supported-error GP. Same49 baseline columns for RF comparison; deployed errorGP69 not replayed.',
        scope='Historical r2 native-input diagnostics; all evaluation data previously inspected; no fit on evaluation and no runtime change.',
        review=previous['review'],role_audit=previous['role_audit'],no_tuning=True)
    save(out/'protocol.json',protocol);(out/'command.txt').write_text(shlex.join(sys.argv)+'\n')
    for name in ['models','predictions','source']:(out/name).mkdir()
    shutil.copy2(Path(__file__),out/'source'/Path(__file__).name)
    import quality_estimation.gp_environment as helper
    shutil.copy2(helper.__file__,out/'source'/Path(helper.__file__).name)
    cache={};frozen=[];quality=[];fit_records=[]
    for seed in protocol['seeds']:
        views={cohort:dict(baseline=base[cohort],photo12=np.c_[base[cohort],embeddings[cohort]])for cohort in data}
        for arm in ['emeans','kmeans']:
            with np.load(rf/'clusters'/f'{arm}_{seed}.npz')as z:
                for cohort in data:
                    extra,_=cluster_features(embeddings[cohort],z['centers'],z['active'])
                    views[cohort][arm]=np.c_[base[cohort],extra]
        for arm in protocol['arms']:
            key=(arm,seed if arm in ['emeans','kmeans']else 0)
            if key not in cache:
                models={};predictions={};fit_times={}
                features=columns+([f'{arm}.context_{j}'for j in range(views['fit'][arm].shape[1]-49)])
                groups=base_groups+['context']*(len(features)-49)
                for task in ['quality','errors']:
                    mask=defined if task=='quality'else np.ones(len(defined),bool)
                    y=targets['whole_frame_iou'][mask,None]if task=='quality'else targets['error_targets'][mask]
                    began=time.perf_counter()
                    model=SpatialQualityGP(**params[task],feature_groups=groups).fit(views['fit'][arm][mask],y)
                    fit_times[task]=time.perf_counter()-began
                    model.feature_names_=np.asarray(features)
                    model.target_names_=np.asarray(['whole_frame_iou']if task=='quality'else['near_error','far_error','offroad_fp'])
                    path=out/'models'/f'{arm}_{key[1]}_{task}.npz';model.save(path);loaded=SpatialQualityGP.load(path)
                    models[task]=model
                    for cohort in ['development','confirmation']:
                        mean,cov=model.predict(views[cohort][arm],observation=task=='quality')
                        m2,c2=loaded.predict(views[cohort][arm],observation=task=='quality')
                        np.testing.assert_array_equal(mean,m2);np.testing.assert_array_equal(cov,c2)
                        predictions.setdefault(cohort,{})[task]=(mean,cov)
                cache[key]=predictions
                fit_records.append(dict(arm=arm,cluster_seed=key[1],features=len(features),active_features=len(models['quality'].selected_),fit_seconds=fit_times))
                print('FITTED',arm,key[1],fit_times,flush=True)
            predictions=cache[key]
            for cohort in ['development','confirmation']:
                qm,qc=predictions[cohort]['quality'];em,ec=predictions[cohort]['errors']
                qsd=np.sqrt(np.maximum(qc[:,0,0],0));utility=em@np.array([1.,.25,.5])
                usd=np.sqrt(np.maximum(np.einsum('i,nij,j->n',np.array([1.,.25,.5]),ec,np.array([1.,.25,.5])),0))
                np.savez_compressed(out/'predictions'/f'{arm}_{seed}_{cohort}.npz',ids=data[cohort]['ids'],
                    q_raw_mean=qm[:,0],q_observation_sd=qsd,error_raw_mean=em,error_latent_covariance=ec,
                    utility_mean=utility,utility_latent_sd=usd)
                for mode,window in [('global',None),('window100',100)]:
                    chosen,details=select(data[cohort]['ids'],utility,seed,window)
                    frozen.append(dict(arm=arm,seed=seed,cohort=cohort,mode=mode,selected=chosen.tolist(),
                        selected_ids=data[cohort]['ids'][chosen].tolist(),details=details))
    save(out/'selections_frozen.json',dict(protocol_sha256=sha(out/'protocol.json'),selections=frozen,
        prediction_sha256={p.name:sha(p)for p in sorted((out/'predictions').glob('*.npz'))},
        labels_used_for_selection=False,previously_inspected_data=True))
    frozen_sha=sha(out/'selections_frozen.json');metrics=[];quality_lookup={}
    # Evaluation labels are accessed only after all GP fits, predictions and selections are fixed.
    eval_targets={}
    for cohort in ['development','confirmation']:
        with np.load(paths[cohort])as z:eval_targets[cohort]=support_aware_targets(z['counts'])
    for row in frozen:
        arm,seed,cohort=row['arm'],row['seed'],row['cohort']
        with np.load(out/'predictions'/f'{arm}_{seed}_{cohort}.npz')as z:
            m=evaluate(np.clip(z['error_raw_mean'],0,1),np.array(row['selected']),data[cohort],eval_targets[cohort])
            if (arm,seed,cohort)not in quality_lookup:
                q=quality_metrics(eval_targets[cohort]['whole_frame_iou'],z['q_raw_mean'],z['q_observation_sd'],data[cohort]['site'])
                quality_lookup[arm,seed,cohort]=q;quality.append(dict(arm=arm,seed=seed,cohort=cohort,**q))
            sd=z['utility_latent_sd'];near=eval_targets[cohort]['near']['error']
            m['utility_sd_near_auc']=float(roc_auc_score(near,sd))if near.any()and not near.all()else None
        metrics.append(dict(arm=arm,seed=seed,cohort=cohort,mode=row['mode'],**m))
    aggregate=[];qaggregate=[]
    for cohort in ['development','confirmation']:
        for arm in protocol['arms']:
            qs=[v for v in quality if v['cohort']==cohort and v['arm']==arm]
            q=dict(cohort=cohort,arm=arm,rows=qs[0]['rows'])
            for k in ['mae','macro_mae','gaussian90_coverage','gaussian90_macro_coverage','gaussian90_width','sd_error_spearman']:
                values=[v[k]for v in qs if v[k]is not None]
                q[k]=float(np.mean(values))if values else None
                q[k+'_min']=float(np.min(values))if values else None;q[k+'_max']=float(np.max(values))if values else None
            qaggregate.append(q)
            for mode in ['global','window100']:
                values=[v for v in metrics if v['cohort']==cohort and v['arm']==arm and v['mode']==mode]
                m=dict(cohort=cohort,arm=arm,mode=mode,rows=values[0]['rows'],selected=values[0]['selected'],near_errors=values[0]['near_errors'])
                for k in ['balanced_brier','near_auc','near_found','near_recall','near_macro_recall','utility_recall','utility_macro_recall','utility_sd_near_auc']:
                    numbers=[v[k]for v in values if v[k]is not None];m[k]=float(np.mean(numbers))if numbers else None
                    m[k+'_min']=float(np.min(numbers))if numbers else None;m[k+'_max']=float(np.max(numbers))if numbers else None
                aggregate.append(m)
    write_csv(out/'quality_comparison.csv',qaggregate);write_csv(out/'review_comparison.csv',aggregate)
    assert frozen_sha==sha(out/'selections_frozen.json')
    summary=dict(status='complete',quality=quality,review=metrics,quality_aggregate=qaggregate,review_aggregate=aggregate,
        fit_records=fit_records,total_seconds=time.perf_counter()-started,
        protocol_sha256=sha(out/'protocol.json'),selection_sha256=frozen_sha,model_reload_predictions_exact=True,
        no_runtime_changes=True,no_adoption=True)
    save(out/'summary.json',summary)
    finalize(out,protocol,summary)


def finalize(out,protocol,summary):
    qaggregate=summary['quality_aggregate'];aggregate=summary['review_aggregate']
    qt={(v['cohort'],v['arm']):v for v in qaggregate};rt={(v['cohort'],v['arm']):v for v in aggregate if v['mode']=='global'}
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained');labels=['GP','GP + photo12','GP + e-means','GP + KMeans']
    for i,cohort in enumerate(['development','confirmation']):
        for j,(key,title,table)in enumerate([('macro_mae','IoU segment-macro MAE (lower)',qt),
            ('balanced_brier','Error balanced Brier (lower)',rt),('near_found','Near errors found at10% budget',rt)]):
            vals=[table[cohort,arm]for arm in protocol['arms']];y=np.array([v[key]for v in vals])
            lo=np.array([v[key+'_min']for v in vals]);hi=np.array([v[key+'_max']for v in vals])
            ax=axes[i,j];ax.bar(range(4),y,yerr=np.maximum(np.array([y-lo,hi-y]),0),capsize=3,color=['#65758b','#4994ac','#38896c','#c08a50'])
            ax.set_xticks(range(4),labels,rotation=15,ha='right',fontsize=8);ax.set_title(cohort+': '+title,fontsize=10)
            for x,value in enumerate(y):ax.annotate(f'{value:.4f}'if key!='near_found'else f'{value:.2f}',(x,value),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
            ax.set_ylim(0,max(hi)*1.2)
    fig.suptitle('GP environment-feature ablation | historical r2 native input | same49 baseline columns\n2500 fit /334 development /590 inspected confirmation | exact RF-study context reuse | no tuning or runtime change',fontsize=11)
    fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.svg');plt.close(fig)
    lines=['GP에 환경 정보를 추가한 비교 · 2026-11-29','',
        '기본49특징 / photo12추가 / e-means 군집표시16+거리16추가 / KMeans 동일추가.',
        'RF 실험의 학습2500/개발334/기존확인590 및 train-only cross-fitted 환경표현과 동일한 군집 중심을 그대로 재사용했다.',
        '현재 GP 품질 모델의 고정 hyperparameter와 오류GP의 고정 hyperparameter를 가져와 각 과제에 동일 적용했다.',
        '오류GP도 비교를 위해49기본열을 사용하므로 현재 운영 오류GP69 모델의 재생은 아니다. Q와 오류는 별개 GP로 학습했다.',
        'RGB/인지/관계/추가환경 묶음의 균형을 반영한 isotropic Matérn3/2. 환경블록 가중치는 튜닝하지 않았다.',
        '기본/photo12 GP는 결정적이므로 한 번 적합하고3개 검수 seed에 재사용. 군집 GP는 각3개 중심 seed로 적합했다.',
        '','3시드 평균 결과: Q오차/오류점수 오차는 낮을수록 좋고, 발견 수는 높을수록 좋다.']
    for cohort in ['development','confirmation']:
        lines.append('\n'+cohort)
        for arm in protocol['arms']:
            q=qt[cohort,arm];m=rt[cohort,arm]
            lines.append(f"{arm}: IoU macro MAE={q['macro_mae']:.6f}, Brier={m['balanced_brier']:.6f}, 오류발견={m['near_found']:.2f}/{m['near_errors']}, 검수={m['selected']}/{m['rows']}, 구간포함률={q['gaussian90_macro_coverage']:.4f}, 폭={q['gaussian90_width']:.4f}")
    lines += ['','해석 범위',
        '구간은 보정하지 않은 Gaussian 관측평균±1.64485SD를0~1로 제한한 참조 구간이다. 현재 배포 Cal 잔차 외피와 다르며90% 보장/실패확률이 아니다.',
        '오류GP의 회귀평균은 Brier 계산에서0~1로 clip하고 검수 순위는 원래 평균의 가중합1/.25/.5를 사용했다. sigma를 검수 우선순위에 추가하지 않았다.',
        '전체풀 검수와 저장pack순100행 블록 검수를 구분했다. 후자는 실제 시간순 ROS 주행 시험이 아니다.',
        '과거 native r2 입력이며 최신 JPEG90 평가가 아니다. 이미 조회한 자료의 새 입력 대조 진단이며 재선택·재튜닝·배포변경은 없다.',
        '3seed는 독립도로 수가 아니다. 같은 지도/구간 의존성과 인지학습 노출, cross-fit/전체분류기 표현 차이는 RF 실험과 동일한 한계다.',
        '', '재실행: PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_gp_environment_ablation.py --rf-study RF_STUDY --reference-gp models/review/final-cycle-20261129/GP_only --output NEW_RUN']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    save(out/'artifacts.json',{str(p.relative_to(out)):sha(p)for p in sorted(out.rglob('*'))if p.is_file()})
    (out/'_SUCCESS').write_text(sha(out/'artifacts.json')+'\n')
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()

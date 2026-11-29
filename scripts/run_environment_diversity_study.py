#!/usr/bin/env python3
"""Frozen RF-first diversity study and descriptive RGB cluster evidence."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import shutil
import sys

import cv2
import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_mutual_info_score,adjusted_rand_score,balanced_accuracy_score,silhouette_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from quality_estimation.environment_diversity import rf_diversity_select,nearest_representatives
from quality_estimation.rf_environment import align_histograms,photo12
from quality_estimation.scene_environment import PHOTO_COLUMNS,photo_summary
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.image_io import read_image,decoded_pixel_sha256
from run_rf_environment_ablation import read,save,sha,load_pack,evaluate


def csv_write(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rf-study',type=Path,required=True)
    p.add_argument('--rgb-root',type=Path,required=True)
    p.add_argument('--rgb-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    rf=a.rf_study/'run';inputs=a.rf_study/'inputs'
    if (rf/'_SUCCESS').read_text().strip()!=sha(rf/'artifacts.json'):raise ValueError('RF context run incomplete')
    for rel,digest in read(rf/'artifacts.json').items():
        if sha(rf/rel)!=digest:raise ValueError('RF source changed: '+rel)
    previous=read(rf/'protocol.json')
    for path,digest in previous['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('RF source input changed: '+path)
    confirmation=next(Path(name)for name in previous['input_sha256']if name.endswith('/confirmation.npz'))
    paths=dict(development=inputs/'development.npz',confirmation=confirmation)
    data={n:load_pack(path)for n,path in paths.items()}
    context=joblib.load(rf/'context_models.joblib');embeddings={};schema=read(inputs/'schema.json')
    for cohort,pack in data.items():
        with np.load(inputs/(cohort+'_histograms.npz'))as z:
            assert z['columns'].tolist()==context['columns']
            h=align_histograms(pack['ids'],z['ids'],z['X'])
        probability={n:m.predict_proba(h)for n,m in context['classifiers'].items()}
        photo=photo_summary(pack['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]])
        embeddings[cohort]=photo12(probability['weather'],probability['presence'],photo,
            context['photo_scaler'].mean_,context['photo_scaler'].scale_)
    assignments={};distances={};cluster_files={}
    for method in ['emeans','kmeans']:
        for seed in previous['seeds']:
            path=rf/'clusters'/f'{method}_{seed}.npz';cluster_files[str(path)]=sha(path)
            with np.load(path)as z:
                for cohort in data:
                    d=cdist(embeddings[cohort][:,z['active']],z['centers'],'euclidean')
                    distances[method,seed,cohort]=d;assignments[method,seed,cohort]=d.argmin(1)
    protocol=dict(version='rf-first-environment-diversity-1',created_utc=datetime.now(timezone.utc).isoformat(),
        scope='New policy comparison on historical r2 native packs, not latest JPEG90 or untouched confirmation.',
        methods=['rf_only','rf_emeans_diversity','rf_kmeans_diversity','random'],seeds=previous['seeds'],
        budgets=[.05,.1,.2],primary_budget=.1,audit_fraction=.1,
        diversity_fraction_of_non_audit=.2,rf_candidate_multiplier=3,
        algorithm='Keep top80% of non-audit RF priority slots. Fill remaining20% from top3x priority candidates, preferring least represented clusters within selected priority, then RF score/ID. Audit10% of total budget from remaining.',
        no_policy_search=True,no_refit=True,no_runtime_change=True,
        same_rf_scores='Frozen baseline49 RF scores, not environment-augmented RF or production-forest replay.',
        representative_rule='Three nearest actual images per cluster, distances/IDs only; no weather, hour or errors used for choice.',
        primary_representative_seed=281128,representative_cohort='confirmation590',
        independent_semantic_metrics='SDK weather/hour evaluate clusters; photo12 itself includes supervised weather/presence probabilities.',
        source_rf_artifacts_sha256=sha(rf/'artifacts.json'),source_protocol_sha256=sha(rf/'protocol.json'),
        cluster_source_sha256=cluster_files,rgb_manifest_sha256=sha(a.rgb_manifest),
        input_sha256={str(path):sha(path)for path in paths.values()})
    save(out/'protocol.json',protocol);(out/'source').mkdir()
    shutil.copy2(Path(__file__),out/'source'/Path(__file__).name)
    import quality_estimation.environment_diversity as helper
    shutil.copy2(helper.__file__,out/'source'/Path(helper.__file__).name)
    (out/'command.txt').write_text(shlex.join(sys.argv)+'\n')
    frozen=[]
    for cohort,pack in data.items():
        for seed in previous['seeds']:
            with np.load(rf/'predictions'/f'baseline_{seed}_{cohort}.npz')as z:
                assert z['ids'].tolist()==pack['ids'].tolist();score=z['score'].copy()
            for fraction in protocol['budgets']:
                budget=int(np.ceil(len(score)*fraction))
                for method in protocol['methods']:
                    if method=='random':
                        chosen=np.random.default_rng(seed).choice(len(score),budget,replace=False)
                        details=dict(reasons=['random']*budget,uses_GT=False)
                    else:
                        kind='emeans'if method=='rf_emeans_diversity'else'kmeans'
                        labels=None if method=='rf_only'else assignments[kind,seed,cohort]
                        chosen,details=rf_diversity_select(pack['ids'],score,labels,budget,seed=seed)
                    frozen.append(dict(cohort=cohort,seed=seed,fraction=fraction,method=method,
                        selected=chosen.tolist(),selected_ids=pack['ids'][chosen].tolist(),details=details))
    representatives={method:nearest_representatives(data['confirmation']['ids'],assignments[method,281128,'confirmation'],
        distances[method,281128,'confirmation'])for method in ['emeans','kmeans']}
    save(out/'choices_frozen.json',dict(protocol_sha256=sha(out/'protocol.json'),selections=frozen,
        representatives=representatives,labels_used_for_selection=False,previously_inspected_cohorts=True))
    freeze_sha=sha(out/'choices_frozen.json')
    # No evaluation counts/weather/hour participate in choices above.
    targets={}
    for cohort in data:
        with np.load(paths[cohort])as z:targets[cohort]=support_aware_targets(z['counts'])
    records=[]
    for row in frozen:
        cohort=row['cohort'];pack=data[cohort];chosen=np.asarray(row['selected']);target=targets[cohort]
        with np.load(rf/'predictions'/f"baseline_{row['seed']}_{cohort}.npz")as z:prediction=z['predictions']
        metrics=evaluate(prediction,chosen,pack,target)
        for method in ['emeans','kmeans']:
            reference=assignments[method,281128,cohort];counts=np.bincount(reference[chosen],minlength=16)
            prob=counts[counts>0]/len(chosen)
            metrics[method+'_clusters_covered']=int((counts>0).sum())
            metrics[method+'_cluster_entropy']=float(-(prob*np.log(prob)).sum())
        metrics['weather_conditions_covered']=len(np.unique(pack['weather'][chosen]))
        metrics['weather_hour_conditions_covered']=len(set(zip(pack['weather'][chosen].tolist(),pack['hour'][chosen].tolist())))
        records.append(dict(cohort=cohort,seed=row['seed'],fraction=row['fraction'],method=row['method'],**metrics))
    aggregate=[]
    metric_keys=['near_found','near_recall','near_macro_recall','utility_recall','utility_macro_recall',
        'emeans_clusters_covered','kmeans_clusters_covered','emeans_cluster_entropy','kmeans_cluster_entropy',
        'weather_conditions_covered','weather_hour_conditions_covered']
    for cohort in data:
        for fraction in protocol['budgets']:
            for method in protocol['methods']:
                subset=[r for r in records if r['cohort']==cohort and r['fraction']==fraction and r['method']==method]
                m=dict(cohort=cohort,fraction=fraction,method=method,rows=subset[0]['rows'],selected=subset[0]['selected'],near_errors=subset[0]['near_errors'])
                for key in metric_keys:
                    vals=[v[key]for v in subset if v[key]is not None]
                    m[key]=float(np.mean(vals))if vals else None
                    m[key+'_min']=float(np.min(vals))if vals else None;m[key+'_max']=float(np.max(vals))if vals else None
                aggregate.append(m)
    csv_write(out/'policy_comparison.csv',aggregate)
    cluster_metrics=[];mapping_rows=[];distribution_rows=[]
    # A weather label for each cluster is learned only from the original cross-fitted train representation.
    with np.load(rf/'cross_fitted_context.npz')as z:train_embedding=z['photo12'].copy();train_ids=z['ids'].copy()
    with np.load(inputs/'quality_fit.npz')as z:
        assert z['ids'].tolist()==train_ids.tolist();train_weather=z['weather'].copy()
    for method in ['emeans','kmeans']:
        with np.load(rf/'clusters'/f'{method}_281128.npz')as z:
            train_labels=cdist(train_embedding[:,z['active']],z['centers']).argmin(1)
            majority={g:int(np.bincount(train_weather[train_labels==g].astype(int),minlength=6).argmax())if np.any(train_labels==g)else int(np.bincount(train_weather.astype(int)).argmax())for g in range(16)}
        for g,label in majority.items():mapping_rows.append(dict(method=method,cluster=g,fit_weather_label=label,fit_rows=int((train_labels==g).sum())))
        for cohort,pack in data.items():
            labels=assignments[method,281128,cohort];counts=np.bincount(labels,minlength=16)
            seed_labels=[assignments[method,seed,cohort]for seed in previous['seeds']]
            cluster_metrics.append(dict(method=method,cohort=cohort,rows=len(labels),nonempty_clusters=int((counts>0).sum()),
                weather_ami=float(adjusted_mutual_info_score(pack['weather'],labels)),hour_ami=float(adjusted_mutual_info_score(pack['hour'],labels)),
                weather_hour_ami=float(adjusted_mutual_info_score([f'{int(w)}_{int(h)}'for w,h in zip(pack['weather'],pack['hour'])],labels)),
                fit_mapped_weather_balanced_accuracy=float(balanced_accuracy_score(pack['weather'],[majority[int(g)]for g in labels])),
                silhouette=float(silhouette_score(embeddings[cohort],labels))if 1<len(np.unique(labels))<len(labels)else None,
                seed_ari=float(np.mean([adjusted_rand_score(seed_labels[i],seed_labels[j])for i,j in [(0,1),(0,2),(1,2)]])),
                mean_center_squared_distance=float(np.mean(distances[method,281128,cohort].min(1)**2))))
            for g in range(16):
                where=labels==g
                for field,values in [('weather',pack['weather']),('hour',pack['hour'])]:
                    for value in np.unique(values):
                        count=int((where&(values==value)).sum())
                        distribution_rows.append(dict(method=method,cohort=cohort,cluster=g,field=field,value=int(value),count=count,
                            cluster_rows=int(where.sum()),fraction=count/int(where.sum())if where.any()else None))
    csv_write(out/'cluster_metrics.csv',cluster_metrics);csv_write(out/'cluster_distributions.csv',distribution_rows)
    csv_write(out/'fit_weather_mapping.csv',mapping_rows)
    # Render complete16-row distributions; representatives never substitute for these denominators.
    for method in ['emeans','kmeans']:
        fig,axes=plt.subplots(1,2,figsize=(12,8),layout='constrained')
        for ax,field in zip(axes,['weather','hour']):
            vals=sorted(set(v['value']for v in distribution_rows if v['field']==field and v['cohort']=='confirmation'))
            matrix=np.array([[next(v['count']for v in distribution_rows if v['method']==method and v['cohort']=='confirmation'and v['cluster']==g and v['field']==field and v['value']==val)for val in vals]for g in range(16)])
            proportions=np.divide(matrix,matrix.sum(1)[:,None],out=np.zeros_like(matrix,dtype=float),where=matrix.sum(1)[:,None]>0)
            im=ax.imshow(proportions,aspect='auto',vmin=0,vmax=1,cmap='Blues')
            ax.set_xticks(range(len(vals)),[f'w{v}'if field=='weather'else f'{v:02}:00'for v in vals]);ax.set_xlabel('SDK '+field)
            ax.set_yticks(range(16),[f'C{g:02} (n={matrix[g].sum()})'for g in range(16)]);ax.set_title('Row fraction; text=frame count')
            for g in range(16):
                for j in range(len(vals)):ax.text(j,g,str(matrix[g,j]),ha='center',va='center',fontsize=8,color='white'if proportions[g,j]>.5 else'black')
        fig.colorbar(im,ax=list(axes),label='Fraction within cluster',shrink=.7)
        fig.suptitle(method+' | confirmation590 | fitted centers unchanged | SDK labels are evaluation only\nClassifier-assisted photo12; distributions are descriptive, not unsupervised weather discovery',fontsize=10)
        fig.savefig(out/(method+'_distributions.png'),dpi=180);plt.close(fig)
    manifest=[json.loads(s)for s in a.rgb_manifest.read_text().splitlines()if s.strip()];image_index={r['sample_id']:r for r in manifest}
    if set(data['confirmation']['ids'])!=set(image_index):raise ValueError('representative RGB manifest population differs')
    image_receipts=[];representative_rows=[];(out/'representatives').mkdir()
    for method in ['emeans','kmeans']:
        pack=data['confirmation'];labels=assignments[method,281128,'confirmation']
        for page in range(4):
            fig,axes=plt.subplots(4,3,figsize=(13.5,11),layout='constrained')
            for offset in range(4):
                g=page*4+offset;chosen=representatives[method][str(g)]
                for j in range(3):
                    ax=axes[offset,j];ax.axis('off')
                    if j>=len(chosen):ax.set_title(f'C{g:02}: no additional member');continue
                    index=chosen[j];sid=str(pack['ids'][index]);row=image_index[sid]
                    bgr,digest=read_image(a.rgb_root,row['image'],cv2.IMREAD_COLOR);rgb=bgr[:,:,::-1]
                    if digest!=row['expected_sha256']['rgb']or decoded_pixel_sha256(rgb)!=pack['pixel_sha256'][index]:
                        raise ValueError('representative RGB hash/pixel mismatch')
                    distance=float(distances[method,281128,'confirmation'][index,g])
                    ax.imshow(rgb);ax.set_title(f'C{g:02} n={int((labels==g).sum())} | nearest#{j+1} | d={distance:.3f}\nw{int(pack["weather"][index])}, {int(pack["hour"][index]):02}:00 | {str(pack["site"][index])}',fontsize=8)
                    representative_rows.append(dict(method=method,cluster=g,rank=j+1,sample_id=sid,distance=distance,
                        weather=int(pack['weather'][index]),hour=int(pack['hour'][index]),site=str(pack['site'][index]),
                        image_relative=row['image'],image_sha256=digest,pixel_sha256=str(pack['pixel_sha256'][index])))
                    image_receipts.append(dict(sample_id=sid,sha256=digest,pixel_sha256=str(pack['pixel_sha256'][index])))
            fig.suptitle(f'{method}: actual RGB representatives | clusters{page*4:02}-{page*4+3:02}\nNearest images selected by center distance only; descriptive examples, not proof of cluster quality',fontsize=11)
            fig.savefig(out/'representatives'/f'{method}_clusters_{page*4:02}_{page*4+3:02}.png',dpi=150);plt.close(fig)
    csv_write(out/'representatives.csv',representative_rows)
    table={(v['cohort'],v['fraction'],v['method']):v for v in aggregate}
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,cohort in enumerate(data):
        for j,(key,title)in enumerate([('near_found','Near errors found'),('utility_macro_recall','Segment-macro utility recall'),('weather_hour_conditions_covered','Weather/hour combinations covered')]):
            values=[table[cohort,.1,m]for m in protocol['methods']];y=np.array([v[key]for v in values]);lo=np.array([v[key+'_min']for v in values]);hi=np.array([v[key+'_max']for v in values])
            ax=axes[i,j];ax.bar(range(4),y,yerr=np.maximum(np.array([y-lo,hi-y]),0),capsize=3,color=['#65758b','#38896c','#c08a50','#999999'])
            ax.set_xticks(range(4),['RF','RF + e-means','RF + KMeans','Random'],rotation=15,ha='right',fontsize=8);ax.set_title(cohort+': '+title,fontsize=10)
            for x,v in enumerate(y):ax.annotate(f'{v:.3f}'if key=='utility_macro_recall'else f'{v:.2f}',(x,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
            ax.set_ylim(0,max(hi)*1.2)
    fig.suptitle('RF-first diversity policy |10% total budget | same frozen RF scores |3 paired seeds\n80% RF priority /20% RF-candidate diversity within non-audit slots;10% audit; historical native r2 data',fontsize=11)
    fig.savefig(out/'policy_comparison.png',dpi=180);plt.close(fig)
    assert freeze_sha==sha(out/'choices_frozen.json')
    save(out/'summary.json',dict(status='complete',aggregate=aggregate,results=records,cluster_metrics=cluster_metrics,
        source_protocol_sha256=sha(out/'protocol.json'),frozen_sha256=freeze_sha,
        representative_count=len(representative_rows),representative_image_receipts=image_receipts,
        no_runtime_changes=True,no_policy_tuning=True))
    lines=['RF 후보의 환경 다양성 선별·군집 설명 자료 · 2026-11-29','',
        '이미지·중심은 학습하지 않고 이전 RF 환경실험의 동결 결과를 재사용했다. 기존 모델/정책/운영manifest는 변경하지 않았다.',
        '자료는 과거native r2 개발334/기존확인590이다. 이미 조회한 자료의 새 정책 진단이며 최신JPEG90/새 독립 시험이 아니다.',
        '5/10/20% 동일 검수예산,주비교10%,감사10%,나머지우선몫20%를 RF상위3배 후보의 덜선택된 군집에서 선택한다.',
        '군집 간 선택 수가 같으면 RF점수/ID로 순서를 정하고, 각군집안에서도 RF상위영상을 먼저 선택한다. 군집번호가 작다고 유리하지 않다.',
        '선택과 대표영상은 GT/날씨/시각 없이 고정한 뒤 평가했다. 같은seed도 잔여집합이 달라 감사영상은 달라질 수 있다.',
        '', '10% 예산 결과(3seed평균; 소수는 실제단일횟수가 아님)']
    for cohort in data:
        lines.append('\n'+cohort)
        for method in protocol['methods']:
            v=table[cohort,.1,method]
            lines.append(f"{method}: 오류{v['near_found']:.2f}/{v['near_errors']}, 검수{v['selected']}/{v['rows']}, utility macro={v['utility_macro_recall']:.6f}, 날씨/시각 조합={v['weather_hour_conditions_covered']:.2f}, e군집수={v['emeans_clusters_covered']:.2f}, K군집수={v['kmeans_clusters_covered']:.2f}")
    lines+=['','군집 해석: SDK날씨/시각은 사후 설명용이다. photo12에 감독분류 확률이 있으므로 비지도 날씨 발견을 주장하지 않는다.',
        '대표이미지는 중심에 가장 가까운 최대3장을 전부 같은규칙으로 선택했다. 좋은장면만 골라낸 성공사례가 아니다.',
        '대표이미지만으로 성능을 증명하지 않는다. 군집별 전체표본 분포/AMI/학습매핑날씨BA/seedARI/silhouette를 함께 보고한다.',
        '군집내 표본은 시간/위치상 상관되어 있다.3seed는 독립도로3개가 아니다. 소수/빈군집과 작은차이를 숨기지 않는다.',
        '한군집은 반드시 하나의날씨/시간을 뜻하지 않는다. 희소군집 또는 중심과먼장면이 오류/안전을 뜻하지 않는다.',
        '대표이미지의 원본파일SHA/디코딩RGB픽셀SHA를 확인했다. GT이미지나 생성이미지를 대표RGB로 사용하지 않았다.',
        '', '재실행: PYTHONPATH=src python3 scripts/run_environment_diversity_study.py --rf-study RF_STUDY --rgb-root RGB_ROOT --rgb-manifest RGB_ONLY.jsonl --output NEW_OUTPUT']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    save(out/'artifacts.json',{str(p.relative_to(out)):sha(p)for p in sorted(out.rglob('*'))if p.is_file()})
    (out/'_SUCCESS').write_text(sha(out/'artifacts.json')+'\n')
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()

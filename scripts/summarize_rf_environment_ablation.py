#!/usr/bin/env python3
"""Render completed RF environment ablation evidence without changing its decisions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run=a.run
    assert (run/'_SUCCESS').read_text().strip()==sha(run/'artifacts.json')
    for path,digest in json.loads((run/'artifacts.json').read_text()).items():
        assert sha(run/path)==digest,path
    d=json.loads((run/'summary.json').read_text());protocol=json.loads((run/'protocol.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False)
    arms=protocol['arms'];cohorts=['development','confirmation'];labels=['RF','RF + photo12','RF + e-means','RF + KMeans']
    table={(v['cohort'],v['mode'],v['arm']):v for v in d['aggregate']}
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,cohort in enumerate(cohorts):
        for j,(key,title)in enumerate([('balanced_brier','Balanced Brier (lower is better)'),
            ('near_found','Near errors found at10% budget'),('utility_macro_recall','Segment-macro utility recall')]):
            rows=[table[cohort,'global',arm]for arm in arms]
            values=np.array([v[key]for v in rows]);lo=np.array([v[key+'_min']for v in rows]);hi=np.array([v[key+'_max']for v in rows])
            ax=axes[i,j];ax.bar(range(4),values,yerr=np.maximum(np.array([values-lo,hi-values]),0),capsize=3,
                color=['#65758b','#4994ac','#38896c','#c08a50'])
            ax.set_xticks(range(4),labels,rotation=15,ha='right',fontsize=8)
            ax.set_title(cohort+': '+title,fontsize=10)
            for x,value in enumerate(values):ax.annotate(f'{value:.4f}'if key!='near_found'else f'{value:.2f}',(x,value),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
            ax.set_ylim(0,max(hi)*1.2)
    fig.suptitle('RF environment-feature ablation | historical r2 native input | same49 base features\n2500 fit /334 development /590 inspected confirmation;3 paired seeds; bars=seed mean, whiskers=seed range; no runtime change',fontsize=11)
    fig.savefig(a.output/'comparison.png',dpi=180);fig.savefig(a.output/'comparison.svg');plt.close(fig)
    lines=['RF에 e-means 환경 정보를 추가하는 통제 비교 · 2026-11-29','',
      '이 실험은 기존 군집 결과 재생이 아니라, 환경 표현을 RF 입력에 실제 추가해 새로 학습한 비교다.',
      '현재 배포 설정은 변경하지 않았다. 입력은 확보된 과거 r2 native 자료이며 최신4,270장/JPEG90 결과로 해석하지 않는다.',
      '','조건: 같은 r2 인지 정체성, 학습2500/개발334/기존 확인590. 현재 운영의49개 오류 입력 열 이름을 기준으로 모든 RF를 새로 적합했다.',
      '기준49열, photo12 추가61열, e-means 군집 표시16+중심거리16 추가81열, KMeans 동일 추가81열.',
      '모든 오류 head는 같은160개 트리/깊이12/leaf3/분기당 후보24개.3개 paired 시드. BO/추가 튜닝 없음.',
      'photo12 분류기는 학습2500장만 사용.50m 블록·25m 완충3fold에서 각 학습행의 held-out 날씨/표시 확률을 만들고 전체 학습 분류기로 외부 자료를 변환했다.',
      '군집은 학습의 cross-fitted photo12에만 적합. 두 알고리즘은 같은 kmeans++ 초기 중심,K16,각20pass/iteration. 같은 반복은 같은 연산량을 뜻하지 않는다.',
      '모든 예측/선택 ID를 고정한 뒤 개발/확인 GT counts를 읽어 집계했다. 자료는 과거에 이미 확인했으므로 새 독립 시험이 아니다.',
      '', '전체 풀10% 검수 결과 (3시드 평균; 소수 발견 수는 한 번의 실제 발견 수가 아니다)']
    for cohort in cohorts:
        lines.append('\n'+cohort)
        for arm in arms:
            v=table[cohort,'global',arm]
            lines.append(f"{arm}: balanced Brier {v['balanced_brier']:.6f}; near {v['near_found']:.2f}/{v['near_errors']} 회수; 검수{v['selected']}/{v['rows']}; utility macro recall {v['utility_macro_recall']:.6f}")
        base=table[cohort,'global','baseline'];photo=table[cohort,'global','photo12'];emeans=table[cohort,'global','emeans'];km=table[cohort,'global','kmeans']
        lines.append(f"e-means의 Brier 감소(양수=개선): 기준 대비 {base['balanced_brier']-emeans['balanced_brier']:+.6f}, photo12 대비 {photo['balanced_brier']-emeans['balanced_brier']:+.6f}, KMeans 대비 {km['balanced_brier']-emeans['balanced_brier']:+.6f}")
        lines.append(f"e-means의 near 발견 수 변화: 기준 대비 {emeans['near_found']-base['near_found']:+.2f}, photo12 대비 {emeans['near_found']-photo['near_found']:+.2f}, KMeans 대비 {emeans['near_found']-km['near_found']:+.2f}")
    importance=[]
    for arm in arms:
        for seed in protocol['seeds']:
            models=joblib.load(run/'models'/f'{arm}_{seed}.joblib')
            for target,m in zip(['near','far','offroad'],models):
                importance.append(dict(arm=arm,seed=seed,target=target,dimensions=m.n_features_in_,
                    environment_importance=float(m.feature_importances_[49:].sum())))
    with (a.output/'environment_feature_importance.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(importance[0]),lineterminator='\n');w.writeheader();w.writerows(importance)
    lines += ['','입력 사용 확인: environment_feature_importance.csv는 추가 입력의 불순도 중요도 합계다. 0이 아닌 값은 실제 사용을 뜻하지만 성능 개선·인과 기여를 입증하지 않는다.',
      '불순도 중요도는 연속값 거리 등에 편향될 수 있다. 성능은 고정 평가 자료의 오차·검수 결과로 판단한다.',
      '', '해석·제한',
      'balanced Brier는 근/원/비도로 목표별0/1클래스의 오차를 균등 평균하고0.6/0.25/0.15로 가중한다. 검수 가치의 가중치1/0.25/0.5와는 별개다.',
      'global 검수는 자료 전체의ceil10%. window100은 저장된pack 순서의100행 블록과 누적ceil10% 차분이다. 실제 시간순 주행 시험으로 주장하지 않는다.',
      '검수는 각 예산의floor10%를 잔여에서 감사 추출한다. 같은seed라도 우선 선택이 다르면 감사 후보 집합도 달라진다.',
      '3시드의 범위는 독립 도로의 신뢰구간이 아니다. 개발3/확인4구간, 같은 지도, 과거 인지학습 노출의 한계가 있다.',
      'cross-fit 학습 표현과 전체 학습 분류기의 평가 표현 사이의 분포 차이는 남는다. 확인 자료로 재선택·재조정하지 않는다.',
      '초기 병렬 숲 재로딩 검사에서 최대2.22e-16의 합산 순서 차이가 나서 중단·보존했다. 최종은 직렬 계산으로 재실행했고 모든 모델의 저장/재로딩 예측이 완전히 일치했다.',
      '입력 정렬·군집 표현·Brier·검수 선택 관련 테스트로 검증했다. 역할 사이ID/픽셀 중복0, 특징/모델/선택/결과SHA와 소스를 원본run에 보존했다.',
      '', '재실행: PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_rf_environment_ablation.py --inputs INPUTS --confirmation CONFIRMATION.npz --base-bundle models/review/final-cycle-20261129/primary --output NEW_RUN',
      '집계: PYTHONPATH=src python3 scripts/summarize_rf_environment_ablation.py --run NEW_RUN --output NEW_REPORT']
    (a.output/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    shutil.copy2(run/'comparison.csv',a.output/'comparison.csv')
    shutil.copy2(Path(__file__),a.output/Path(__file__).name)
    (a.output/'evidence.json').write_text(json.dumps(dict(run_summary_sha256=sha(run/'summary.json'),
        protocol_sha256=sha(run/'protocol.json'),selection_sha256=sha(run/'selections_frozen.json'),
        cluster_seed_ari=d['cluster_seed_ari'],total_seconds=d['total_seconds'],classifier_and_context_seconds=d['classifier_and_context_seconds'],
        files_sha256={p.name:sha(p)for p in a.output.iterdir()if p.is_file()}),indent=2)+'\n')
    print(a.output/'REPORT.txt')


if __name__=='__main__':main()

"""Publish auditable tables from completed runs only; never publish a ranking from a partial matrix."""
import argparse,csv,hashlib,io,json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from datetime import datetime
import numpy as np

S=Path(__file__).resolve().parent
RUN=Path('/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207')
OUT=S/'results'
ROUNDS=('round1','round2','round3')
ARMS=('Random','OLS','RF','GP')
WEATHER=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,s):
    tmp=p.with_suffix('.tmp');tmp.write_text(s);tmp.replace(p)
def table(p,items):
    if not items:return
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items);write(p,f.getvalue())
def main(require):
    OUT.mkdir(exist_ok=True)
    seal=OUT/'release.json';marker=OUT/'_SUCCESS'
    if seal.exists() and marker.exists() and marker.read_text().strip()==sha(seal):
        if require:
            for name,digest in read(seal)['artifacts'].items():assert sha(OUT/name)==digest
        return
    policy=read(S/'locked/experiment.json')
    index=[];selection=[];metrics=[];cells=[];details=[];evals={};actual_time={}
    for k in ROUNDS:
        summ=RUN/k/'selection/complete.json'
        if summ.is_file():
            sums=read(summ);rows=sums['rows']
            for a in ARMS:
                d=sums['arms'][a]
                selection.append(dict(round=k,arm=a,eligible_candidates=rows,admitted=d['rows'],critical_found=d['critical_found'],critical_total=d['critical_total'],critical_recall=d['recall'],critical_precision=d['precision'],weighted_error_recall=d['weighted_recall'],unresolved_selected=d['unresolved_selected'],quality_MAE=d.get('quality_mae'),critical_AP=d.get('critical_AP_known'),selection_file_sha=d['ids_sha256']))
        for a in ARMS:
            p=RUN/k/a/'model'
            if not (p/'_SUCCESS').is_file():continue
            meta=read(p/'run.json');assert sha(p/'run.json')==(p/'_SUCCESS').read_text().strip()
            assert meta['initial_checkpoint_sha256']==policy['parent_sha256']
            out=read(p/'summary.json');actual_time[k,a]=out.get('elapsed_seconds')
            for step,name in [(10000,'milestones/step_010000.pt'),(18000,'checkpoint.pt')]:
                ck=p/name;assert sha(ck)==meta['artifact_sha256'][name]
                index.append(dict(round=k,arm=a,step=step,checkpoint=str(ck),checkpoint_sha256=meta['artifact_sha256'][name],initial_sha256=meta['initial_checkpoint_sha256'],protocol_sha256=meta['protocol_sha256'],admitted_sha256=meta['artifact_sha256']['new_manifest.jsonl'],replay_sha256=meta['artifact_sha256']['replay_manifest.jsonl'],verified_run_sha256=sha(p/'run.json')))
    for p in sorted((RUN/'evaluation').glob('*/*/*/summary.json')):
        s=read(p);k,a,step=s['round'],s['arm'],s['step'];evals[k,a,step]=s;sets=s['sets']
        for panel,d in sets.items():
            assert sha(p.with_name(panel+'.npz'))==d['frames_sha256']
            for cell in d.get('cells',[]):
                cells.append(dict(round=k,arm=a,step=step,panel=panel,site=cell['site'],weather=WEATHER[cell['weather']],hour=cell['hour'],frames=cell['rows'],lane_iou=cell['iou']))
            for dim in ('by_weather','by_hour','by_site','by_view'):
                for label,v in d.get(dim,{}).items():
                    details.append(dict(round=k,arm=a,step=step,panel=panel,group=dim[3:],value=WEATHER[int(label)] if dim=='by_weather' else label,lane_iou=v))
        metrics.append(dict(round=k,arm=a,step=step,confirmation_cell_macro=sets['confirmation']['cell_macro_iou'],confirmation_pixel_iou=sets['confirmation']['pooled_iou'],confirmation_critical_rate=sets['confirmation']['critical_error_rate'],general_1260_macro=sets['general_validation']['cell_macro_iou'],general_development_360=sets['general_validation']['development_macro'],general_archive_confirmation_180=sets['general_validation']['confirmation_macro'],clock_720=sets['general_validation']['clock_macro'],retention_1404_pooled=sets['mv6_val']['pooled_iou'],checkpoint_sha256=s['checkpoint_sha256']))
    tc=len(index)//2;vc=len(metrics)
    table(OUT/'weights.csv',index);table(OUT/'selection.csv',selection);table(OUT/'perception.csv',metrics);table(OUT/'weather_hour_road.csv',cells);table(OUT/'subgroups.csv',details)
    status=dict(updated=datetime.now().astimezone().isoformat(),trained=tc,total_training=12,evaluated_checkpoints=vc,expected_evaluations=25,selections=len(selection),expected_selections=12)
    write(OUT/'status.json',json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    if tc!=12 or vc!=25 or len(selection)!=12:
        if require:raise RuntimeError(status)
        return
    base=evals['parent','m-v6',0]['sets']['confirmation']['cell_macro_iou']
    paired=[]
    for k in ROUNDS:
        rand=evals[k,'Random',18000]['sets']['confirmation']
        for arm in ARMS:
            d=evals[k,arm,18000]['sets']['confirmation']
            diff=[v['iou']-u['iou'] for v,u in zip(d['cells'],rand['cells']) if (v['site'],v['weather'],v['hour'])==(u['site'],u['weather'],u['hour'])]
            assert len(diff)==432
            paired.append(dict(round=k,arm=arm,confirmation_macro=d['cell_macro_iou'],delta_vs_random=mean(diff),delta_vs_parent=d['cell_macro_iou']-base,cells_above_random=sum(x>0 for x in diff),cells_below_random=sum(x<0 for x in diff),equal_cells=sum(x==0 for x in diff)))
    table(OUT/'paired.csv',paired)
    txt=['# 교정 GT 기반 세 회차 선별·재학습 결과','','세 회차 모두 같은 m-v6 Medium EMA에서 시작했다. 각 회차에서 신규 4,096장을 편입하고 원래 학습 26,001장을 재사용했다. 배치당 신규 4장·기존 4장, 시드 20261205, 18,000스텝을 고정했다. 10,000스텝 수치는 중간 저장본 평가다.','',
         '## 최종 일반도로 2,160장','','각 칸은 세 도로 × 여섯 날씨 × 24시간에서 셀별 픽셀 IoU를 구한 뒤 432개 셀에 동일한 가중치를 준 값이다. m-v6 기준값은 '+f'{base:.5f}이다.','',
         '| 선별 | 1회차 | 2회차 | 3회차 | 3회 평균 | 무작위 대비 평균 변화 |','|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        aa=[v for v in paired if v['arm']==arm]
        txt.append('| '+arm+' | '+' | '.join(f"{v['confirmation_macro']:.5f}" for v in aa)+f" | {mean(v['confirmation_macro'] for v in aa):.5f} | {mean(v['delta_vs_random'] for v in aa):+.5f} |")
    txt+=['','## 선별한 중요 오류','','중요 오류는 근거리 누락·오검출 또는 상부·보닛 오검출이다. 정답 가시성은 영상 대비에 근거한 대리 지표다. 정밀도는 회수 오류 장수 / 4,096, 회수율은 회수 오류 장수 / 해당 회차 전체 중요 오류 장수로 계산했다. 원거리 오류는 가중 효용에 0.25를 반영한다.','','| 회차 | 방법 | 회수 / 전체 | 정밀도 | 회수율 | 품질 예측 MAE |','|---|---|---:|---:|---:|---:|']
    for v in selection:
        mae=v['quality_MAE'];txt.append(f"| {v['round']} | {v['arm']} | {v['critical_found']:,} / {v['critical_total']:,} | {v['critical_precision']:.1%} | {v['critical_recall']:.1%} | "+('—' if mae is None else f'{mae:.4f}')+' |')
    txt+=['','## 해석 범위','','1회차는 기존 특징·정책 개발에 사용한 후보를 도로별 교차 적합으로 다시 평가했다. 2·3회차는 새 주행에 동일한 1회차 선별기를 적용했다. 선별기 입력은 영상과 m-v6 출력에서 추출한 28열이다. 날씨·시각·GT는 평가에 사용했다. GP의 불확실성은 진단용으로 저장했다.','','회차마다 원본 가중치로 돌아가므로 회차 차이는 다른 후보 풀을 사용한 결과다. 2·3회차는 같은 69개 도로에서 별도 세션으로 수집했다. 1회차와 일반도로 검증은 도로 한 곳이 겹친다. 학습 시드는 하나이며 후보와 도로가 분리된 최종 시험은 일반도로 세 곳에 한정된다. 회수율 개선과 인지모델 IoU 개선은 각각의 표에서 판단한다. 유도 점선 교정은 1회차 1,988장에 적용됐으며 불확실한 조각은 원래 라벨을 유지했다.','',
          '## 결과 파일','','[체크포인트와 해시](weights.csv) · [선별 지표](selection.csv) · [두 학습 시점의 평가](perception.csv) · [최종 확인의 대응 비교](paired.csv) · [날씨·시간·도로별 결과](subgroups.csv) · [개별 평가 셀](weather_hour_road.csv)']
    write(OUT/'결과.md','\n'.join(txt)+'\n')
    write(OUT/'_SUCCESS',sha(OUT/'결과.md')+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');main(ap.parse_args().require_complete)

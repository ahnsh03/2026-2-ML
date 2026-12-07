"""Render from evaluated final checkpoints only. Every arm and planned round occupies one row."""
import csv,hashlib,io,json,os,shutil,sys
from pathlib import Path
from datetime import datetime
from statistics import mean
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
SRC=Path(__file__).resolve().parent
OLD=SRC.parent/'three_round_corrected_20261207'
IND=Path('/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207')
BANK=IND.parent/'cumulative-corrected-20261208'
OUT=SRC/'results';ARMS=['Random','OLS','RF','GP']
COLOR=dict(Random='#505962',OLS='#ba5517',RF='#13764d',GP='#175dac')
MARK=dict(Random='o',OLS='s',RF='^',GP='D')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return list(csv.DictReader(path.open()))
def write(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data if isinstance(data,bytes) else data.encode());tmp.replace(p)
def write_csv(p,r):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r);write(p,f.getvalue())
def js(p):return json.loads(p.read_text())
def fig_out(fig,p):
    tmp=p.with_suffix('.wip.png');fig.savefig(tmp,dpi=200,facecolor='white');tmp.replace(p);plt.close(fig)
def table_figure(ind,out):
    fig,ax=plt.subplots(figsize=(11.8,6.6));fig.subplots_adjust(left=.045,right=.975,bottom=.10,top=.81);ax.axis('off')
    fig.text(.045,.935,'Independent retraining from m-v6',size=24,weight='bold',color='#202d3a')
    fig.text(.045,.88,'4,096 frames selected per method and round  •  identical 18,000-step training budget',size=13,color='#374758')
    content=[]
    for i,r in enumerate(ind):
        content.append([r['round'] if i%4==0 else '',r['arm'],f"{r['critical_found']:,} / 4,096",f"{r['critical_recall']:.1%}",f"{r['test_iou']:.2%}",f"{r['delta_random_pp']:+.2f}"])
    t=ax.table(cellText=content,colLabels=['Round','Method','Errors in selection','Error recall','Test lane IoU','Δ random (pp)'],cellLoc='center',bbox=[0,0,1,1],colWidths=[.09,.14,.23,.17,.18,.19]);t.auto_set_font_size(False);t.set_fontsize(12)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('white');cell.set_linewidth(.7)
        if not i:cell.set_facecolor('#233b50');cell.set_text_props(color='white',weight='bold')
        else:
            cell.set_facecolor('#e9eff3' if ((i-1)//4)%2==0 else '#f5f6f7')
            if j==1:cell.set_text_props(color=COLOR[ind[i-1]['arm']],weight='bold')
    fig.text(.045,.045,'Recall denominator: all critical errors in the candidate pool. Test IoU: equal mean over 432 road × weather × hour cells.',size=10,color='#3b4955')
    fig_out(fig,out)
def graph(cum,p):
    fig,ax=plt.subplots(figsize=(10.2,5.7));fig.subplots_adjust(left=.115,right=.96,bottom=.16,top=.78)
    fig.text(.11,.92,'Cumulative retraining by selection method',fontsize=22,weight='bold',color='#202d3a')
    fig.text(.11,.855,'2,160 held-out frames  •  equal mean over 432 road × weather × hour cells',fontsize=12,color='#374758')
    for a in ARMS:
        data=[r for r in cum if r['arm']==a and r['test_iou'] is not None]
        ax.plot([r['new_labels'] for r in data],[r['test_iou'] for r in data],label=a,color=COLOR[a],lw=2.2,marker=MARK[a],ms=7,markeredgecolor='white',markeredgewidth=.65)
    ax.set_xticks([0,4096,8192,12288],['0','4,096','8,192','12,288']);ax.set_xlabel('Cumulative new labels',fontsize=12);ax.set_ylabel('Macro lane IoU',fontsize=12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0));ax.grid(axis='y',alpha=.24);ax.spines[['top','right']].set_visible(False);ax.set_xlim(-330,12600)
    ax.legend(loc='lower right',frameon=False,ncol=2)
    fig_out(fig,p)
def all_data():
    per=read(OLD/'results/perception.csv');sel=read(OLD/'results/selection.csv');base=next(r for r in per if r['step']=='0')
    bv=float(base['confirmation_cell_macro']);ret=float(base['retention_1404_pooled']);ind=[];cum=[];checks=[]
    for a in ARMS:cum.append(dict(round=0,arm=a,new_labels=0,test_iou=bv,delta_random_pp=0.,retention_iou=ret,retention_delta_mv6_pp=0.,general_iou=float(base['general_1260_macro']),checkpoint_sha256=base['checkpoint_sha256']))
    for i in (1,2,3):
        k=f'round{i}'
        rand=float(next(v['confirmation_cell_macro'] for v in per if (v['round'],v['arm'],v['step'])==(k,'Random','18000')))
        for a in ARMS:
            v=next(v for v in per if (v['round'],v['arm'],v['step'])==(k,a,'18000'));s=next(s for s in sel if (s['round'],s['arm'])==(k,a));val=float(v['confirmation_cell_macro']);rt=float(v['retention_1404_pooled'])
            ind.append(dict(round=i,arm=a,candidates=int(s['eligible_candidates']),selected=4096,critical_found=int(s['critical_found']),critical_total=int(s['critical_total']),critical_recall=float(s['critical_recall']),test_iou=val,delta_random_pp=100*(val-rand),retention_iou=rt,retention_delta_mv6_pp=100*(rt-ret)))
            root=IND if i==1 else BANK
            ck=root/k/a/'model/checkpoint.pt'
            ev=root/'evaluation'/k/a/'18000/summary.json'
            if ev.exists():
                data=js(ev);assert data['round']==k and data['arm']==a and data['step']==18000 and data['checkpoint_sha256']==digest(ck)
                v=data['sets'];assert len(v['confirmation']['cells'])==432 and v['confirmation']['rows']==2160 and v['mv6_val']['rows']==1404
                ci=v['confirmation']['cell_macro_iou'];ri=v['mv6_val']['pooled_iou'];gi=v['general_validation']['cell_macro_iou']
                ckhash=data['checkpoint_sha256'];model=ck.parent;run=js(model/'run.json');assert digest(model/'run.json')==(model/'_SUCCESS').read_text().strip()
                parent=run.get('training_start_checkpoint_sha256',run['initial_checkpoint_sha256'])
                expected=next(r['checkpoint_sha256'] for r in cum if r['arm']==a and r['round']==i-1)
                assert expected==parent
                assert run['new_rows']==4096 and run['replay_rows']==26001+4096*(i-1) and run['steps']==18000
                checks.append(dict(round=i,arm=a,round1_reused=i==1,checkpoint=str(ck),sha256=ckhash,parent_sha256=parent,run_sha256=digest(model/'run.json'),selection=str(root/k/('selection' if i==1 else a)/(a+'.json' if i==1 else 'selected.json')),admissions_sha256=run['artifact_sha256']['new_manifest.jsonl'],replay_sha256=run['artifact_sha256']['replay_manifest.jsonl'],evaluation=str(ev),evaluation_sha256=digest(ev)))
            else:ci=ri=gi=ckhash=None
            cum.append(dict(round=i,arm=a,new_labels=i*4096,test_iou=ci,delta_random_pp=None,retention_iou=ri,retention_delta_mv6_pp=None if ri is None else 100*(ri-ret),general_iou=gi,checkpoint_sha256=ckhash))
    for r in cum:
        rand=next(v for v in cum if v['round']==r['round'] and v['arm']=='Random')['test_iou']
        if rand is not None and r['test_iou'] is not None:r['delta_random_pp']=100*(r['test_iou']-rand)
    return ind,cum,checks
def main():
    out=OUT
    ind,cum,checks=all_data();n=len(checks);stamp=datetime.now(ZoneInfo('Asia/Seoul'))
    write_csv(out/'independent.csv',ind);write_csv(out/'cumulative.csv',cum);write_csv(out/'checkpoints.csv',checks)
    if not (out/'independent_table.png').exists():table_figure(ind,out/'independent_table.png')
    graph(cum,out/'cumulative_curve.png')
    def show(v,typ):
        return '대기' if v is None else format(v,typ)
    lines=['# 독립·누적 차선 인지 실험 발표 요약','',f'한국시간 {stamp:%m월 %d일 %H:%M} 집계. 독립 12/12건, 누적 {n}/12건의 최종 평가를 확인했다. 누적 1회차 4건은 독립 1회차와 같은 가중치다.','','## 같은 검수량으로 실제 오류를 얼마나 더 찾았나','']
    counts={a:sum(v['critical_found'] for v in ind if v['arm']==a) for a in ARMS};total=sum(r['critical_total'] for r in ind if r['arm']=='Random')
    lines.append(f'세 독립 후보 묶음에는 중요 오류가 {total:,}건 있었다. 방식별로 총 12,288장을 선별했다. '+' · '.join(f'{a} {counts[a]:,}건(회수율 {counts[a]/total:.1%})' for a in ARMS)+f'. 가장 많이 찾은 RF는 무작위의 {counts["RF"]/counts["Random"]:.2f}배를 회수했다. 중요 오류는 근거리 누락·오검출 또는 상부·보닛 오검출이라는 교정 GT 기반 정의다.')
    lines+=['','## 선별이 실제 차선 인지 개선으로 이어졌나','']
    lines.append('같은 원본 m-v6에서 매번 다시 시작했을 때, 독립 3회 평균 차선 IoU는 '+' · '.join(f"{a} {mean(v['test_iou'] for v in ind if v['arm']==a):.2%}" for a in ARMS)+'. 세 방법 모두 세 회차에서 무작위를 앞섰다. 독립 회차별 1위는 RF, GP, OLS 순이다. 점수는 후보와 도로가 분리된 고정 최종 시험 2,160장의 도로 3곳 × 날씨 6가지 × 24시간, 432개 조합을 같은 비중으로 평균했다.')
    lines+=['','## 누적 학습에서도 효과가 유지됐나','']
    if n==12:
        for i in (1,2,3):
            row=[r for r in cum if r['round']==i]
            lines.append(f"- 신규 라벨 {4096*i:,}장 시점에 "+' · '.join(f"{v['arm']} {v['test_iou']:.2%} ({v['delta_random_pp']:+.2f}%p)" for v in row)+'.')
        last=[r for r in cum if r['round']==3];top=max(last,key=lambda x:x['test_iou'])
        lines+=['',f"12,288장에서 최종 IoU 1위는 {top['arm']}({top['test_iou']:.2%})였다. 무작위 대비 차이는 {top['delta_random_pp']:+.2f}%p였다. "+
                ' '.join(f"{r['arm']}는 직전 회차 대비 {100*(r['test_iou']-next(v['test_iou'] for v in cum if v['round']==2 and v['arm']==r['arm'])):+.2f}%p였다." for r in last)]
        repeat=[]
        for a in ARMS[1:]:
            points=[r for r in cum if r['round'] and r['arm']==a]
            wins=sum(r['delta_random_pp']>0 for r in points)
            repeat.append(f"{a} {wins}/3회(최종 {points[-1]['delta_random_pp']:+.2f}%p)")
        lines+=['','같은 회차 무작위보다 IoU가 높았던 횟수는 '+', '.join(repeat)+'였다. 기존 1,404장에서 m-v6의 IoU는 '+f"{cum[0]['retention_iou']:.2%}였고, 최종 "+' · '.join(f"{r['arm']} {r['retention_iou']:.2%}" for r in last)+'였다.']
    else:lines.append(f'현재 12개 중 {n}개를 고정 시험으로 평가했다. 대기 칸은 평가가 끝날 때 채운다.')
    lines+=['','| 누적 신규 라벨 | 방식 | 최종 시험 IoU | 무작위 대비 %p | 기존 1,404장 IoU | 기존셋 m-v6 대비 %p |','|---:|---|---:|---:|---:|---:|']
    lines.append(f"| 0 | m-v6 | {cum[0]['test_iou']:.2%} | — | {cum[0]['retention_iou']:.2%} | — |")
    for v in cum:
        if v['round']:lines.append(f"| {v['new_labels']:,} | {v['arm']} | {show(v['test_iou'],'.2%')} | {show(v['delta_random_pp'],'+.2f')} | {show(v['retention_iou'],'.2%')} | {show(v['retention_delta_mv6_pp'],'+.2f')} |")
    lines+=['','## 해석과 재현','',
            '독립 실험은 같은 m-v6의 오류를 대상으로 삼는다. 누적 실험은 각 방식이 만든 직전 인지모델로 새 후보를 판단한다. 각 방식에 노출된 과거 4,096장 또는 8,192장의 정답만 써서 선별기를 다시 보정하고 새 후보의 선택 목록을 고정했다. 같은 회차의 무작위 대비 차이는 공통 시험셋에서 직접 비교할 수 있다. 반복 학습 자체와 표본 선별 양쪽이 0장 대비 향상에 기여하므로 선별의 추가 효과는 무작위 대비 차이로 읽는다.','',
            '모든 단계는 통합 28열과 환경 임계, 선별 예산 4,096장, 배치 구성 4+4, 18,000스텝과 시드를 고정했다. GP 불확실성은 진단값으로 기록했다. 학습 시드는 하나다. 1회차는 정책 개발에 사용한 후보이고 2·3회차는 같은 69개 링크에서 별도 주행으로 수집했다. 최종 일반도로 세 곳은 세 회차 후보 도로와 분리했다. 기존 1,404장은 전체 픽셀 기준 IoU, 최종 2,160장은 조건 균등 IoU다.','',
            '[독립 실험 표](independent_table.png) · [누적 그래프](cumulative_curve.png) · [독립 원수치](independent.csv) · [누적·유지 성능](cumulative.csv) · [가중치·선별 목록 원장](checkpoints.csv)']
    write(out/'발표요약.md','\n'.join(lines)+'\n');write(out/'status.json',json.dumps(dict(kst=stamp.isoformat(),independent=12,cumulative=n,remaining=12-n),indent=2))
    if 'snapshot' in sys.argv:
        directory=SRC/'snapshot_1000KST';directory.mkdir(exist_ok=True)
        if not (directory/'status.json').exists():
            for name in ['independent.csv','independent_table.png','cumulative.csv','cumulative_curve.png','발표요약.md','checkpoints.csv','status.json']:shutil.copy2(out/name,directory/name)
    print('independent',12,'cumulative',n,'remaining',12-n)
if __name__=='__main__':main()

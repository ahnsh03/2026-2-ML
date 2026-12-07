"""Presentation figure for the complete matrix; separate selection and downstream scales."""
import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent/'results'
def read(name):
    with (p/name).open() as f:return list(csv.DictReader(f))
def summarize_dayparts():
    cells=defaultdict(list)
    for row in read('weather_hour_road.csv'):
        if row['panel']!='confirmation' or int(row['step']) not in (0,18000):
            continue
        hour=int(row['hour'])
        period='day' if 8<=hour<=15 else 'transition' if hour in (5,6,7,16,17,18) else 'night'
        cells[row['round'],row['arm'],period].append(float(row['lane_iou']))
    result=[]
    expected={'day':144,'transition':108,'night':180}
    for (k,arm,period),values in sorted(cells.items()):
        assert len(values)==expected[period]
        score=mean(values)
        result.append(dict(round=k,arm=arm,daypart=period,road_weather_hour_cells=len(values),
                           frames=5*len(values),cell_macro_lane_iou=score,
                           delta_vs_parent=score-mean(cells['parent','m-v6',period]),
                           delta_vs_paired_random=None if k=='parent' else score-mean(cells[k,'Random',period])))
    assert len(result)==39
    with (p/'confirmation_dayparts.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)

def build():
    summarize_dayparts()
    pairs=read('paired.csv');sel=read('selection.csv');assert len(pairs)==len(sel)==12
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    colors=['#666666','#c56315','#27845b','#2056a5']
    for arm,c in zip(['Random','OLS','RF','GP'],colors):
        for ax,rows,metric in [(axes[0],sel,'critical_precision'),(axes[1],pairs,'confirmation_macro')]:
            data=sorted((r for r in rows if r['arm']==arm),key=lambda r:r['round'])
            ax.plot([1,2,3],[float(r[metric])*100 for r in data],color=c,marker='o',lw=2,label=arm)
    base=next(float(r['confirmation_cell_macro']) for r in read('perception.csv') if r['round']=='parent')
    axes[1].axhline(100*base,color='#909090',ls='--',lw=1.4,label='m-v6')
    for ax,title,label in zip(axes,['Errors found before retraining','Perception after retraining'],['Critical errors among 4,096 selected (%)','Road × weather × hour macro lane IoU (%)']):
        ax.set_title(title);ax.set_xticks([1,2,3],['Round 1','Round 2','Round 3']);ax.set_ylabel(label);ax.set_xlim(.85,3.15);ax.grid(axis='y',alpha=.23)
        ax.spines[['top','right']].set_visible(False)
    axes[1].legend(fontsize=9,ncol=3,loc='best')
    fig.savefig(p/'three_round_comparison.png',dpi=220);plt.close(fig)
if __name__=='__main__':build()

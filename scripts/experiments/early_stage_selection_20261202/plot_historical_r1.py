"""Audit an older published positive lane result with its failed adoption gates."""
import argparse,json,hashlib,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():raise ValueError('Preserve prior audit')
    e=json.loads(a.evidence.read_text());r=e['final_results'];pairs=r['pairs'];assert len(pairs)==3 and r['verdict']=='maintain'
    delta=np.array([x['risk_minus_random']['iou']for x in pairs]);assert abs(delta.mean()-r['mean_delta']['iou'])<1e-12
    floor=e['retention_reference']['metrics']['retention']['stopline']-e['retention_reference']['limits']['original_class_view_loss_max']
    a.output.mkdir(parents=True);fig,axes=plt.subplots(1,3,figsize=(13,4.2),constrained_layout=True)
    x=np.arange(3);seeds=[str(p['seed'])for p in pairs]
    lo=np.array([p['condition_bootstrap']['gain95_interval'][0]*100 for p in pairs]);hi=np.array([p['condition_bootstrap']['gain95_interval'][1]*100 for p in pairs])
    axes[0].bar(x,delta,color='#317eaa');axes[0].errorbar(x,delta,yerr=[delta-lo,hi-delta],fmt='none',color='#344b62',capsize=3)
    axes[0].axhline(0,color='#344b62',lw=.8);axes[0].set(ylabel='Risk minus matched random (IoU pp)',title='Lane improvement across all three seeds')
    for i,p in enumerate(pairs):
        for j,(arm,color)in enumerate([('Risk2048','#317eaa'),('Random2048','#d09b47')]):
            axes[1].bar(i+(j-.5)*.36,p['arms'][arm]['metrics']['fn'],width=.34,color=color,label=arm if i==0 else None)
            margin=(p['arms'][arm]['retention']['retention']['stopline']-floor)*100
            axes[2].bar(i+(j-.5)*.36,margin,width=.34,color=color)
    axes[1].set(ylabel='Near-FN frames /590',title='Near-road misses; all 590 frames counted');axes[1].legend(frameon=False,fontsize=8)
    axes[2].axhline(0,color='#a63e3e',lw=1);axes[2].set(ylabel='Stopline IoU minus original retention floor (pp)',title='Retention fails for both arms in one seed')
    for ax in axes:ax.set(xticks=x,xticklabels=seeds,xlabel='Optimizer seed');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Earlier r1: RF curation improved lanes, retention failed',fontsize=13)
    fig.text(.5,-.045,'RF error ranking (74 features) with a 10% random audit. Fixed 2,048-frame banks and three optimizer seeds.\n'
             'Lane IoU uses441supported frames/3sites;590frames for FN/FP. Mean FP increases0.33; stopline gate fails. Opened historical cohort, not a new test.',ha='center',fontsize=8)
    for ext in ['png','svg']:fig.savefig(a.output/f'11_historical_r1_risk_tradeoff.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    table=[]
    for p in pairs:
        for arm in ['Risk2048','Random2048']:
            d=p['arms'][arm]
            table.append(dict(seed=p['seed'],arm=arm,IoU_percent=d['metrics']['iou'],near_FN_frames=d['metrics']['fn'],near_FP_frames=d['metrics']['fp'],stopline_IoU=d['retention']['retention']['stopline'],stopline_floor=floor,retention_failed_heads=';'.join(d['retention_failures']),checkpoint_sha256=d['checkpoint_sha256']))
    with(a.output/'historical_r1_all_seeds.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    receipt=dict(version='historical-r1-scope-preserving-export-1',source_evidence_sha256=hashlib.sha256(a.evidence.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mean_lane_gain_pp=float(delta.mean()),all_three_seed_gains_positive=bool((delta>0).all()),original_all_gate_verdict=r['verdict'],original_retention_ok=r['retention_ok'],ranker='RF74 supported-error mean +10%random audit; not GP-only',uses_new_confirmation_results=False,scope='Retrospective source audit; same fixed banks and previously opened historical cohort. Never hide near-FP/stopline failure or use this as a latest-r4/GP-only superiority claim.')
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()

"""Export English paper-page figures from sealed GP-cycle evidence."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common.bridge import sha256_file
from scripts.experiments.gp_event_20261130.choose_latest_perception import load,latest_metrics


def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--drive',type=Path,help='Optional actual final demo directory, never a synthesized trace')
    a=p.parse_args();s=a.study;o=a.output
    if o.exists():raise ValueError('preserve a previous figure export')
    o.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':180})
    records={};sources={}
    def evidence(rel):
        path=s/rel;sources[rel]=sha256_file(path);return read(path)
    def export(fig,name):
        fig.savefig(o/(name+'.png'),bbox_inches='tight',facecolor='white')
        fig.savefig(o/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)
    # The flow chart describes software semantics, not an empirical accuracy claim.
    fig,ax=plt.subplots(figsize=(14,5.8));ax.set(xlim=(0,14),ylim=(0,5.8));ax.axis('off')
    def box(x,y,w,h,label,color='#eef4fa'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor=color,edgecolor='#4b657e',linewidth=1.1));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=11)
    def arrow(x1,y1,x2,y2,label=None):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','color':'#526477','lw':1.4})
        if label:ax.text((x1+x2)/2,(y1+y2)/2+.12,label,ha='center',fontsize=9,color='#536474')
    box(.2,3.4,2.2,.85,'Front RGB\nNative JPEG')
    box(3,3.4,2.25,.85,'TwinLiteNet+ Medium\nMarking predictions')
    box(5.9,3.4,2.1,.85,'Nine fixed regions\nSelected features')
    box(8.7,3.9,2.4,.8,'Quality GP\nWhole-image IoU')
    box(8.7,2.5,2.4,.8,'Review GP\nMean error utility','#fff0df')
    box(11.7,2.5,1.95,.8,'Event-only\nRGB clips','#fff0df')
    for x1,x2 in [(2.4,3),(5.25,5.9)]:arrow(x1,3.82,x2,3.82)
    arrow(8,3.82,8.7,4.3);arrow(8,3.82,8.7,2.9);arrow(11.1,2.9,11.7,2.9)
    box(8.7,.95,4.95,.8,'Optional GT exploration: conditional information\nUncertainty is not a failure verdict','#e9f3ec')
    arrow(9.9,3.9,9.9,3.55);ax.text(10.05,3.58,'covariance',fontsize=9,color='#536474')
    arrow(11.2,4.3,13.6,1.75)
    box(.5,.95,6.6,.8,'Offline GT / QA → retrain perception → refit GP\nDevelopment choice → unopened confirmation → versioned release')
    arrow(11.7,2.5,6.3,1.75);arrow(3.8,1.75,3.8,3.4)
    ax.text(.2,5.35,'A GT-free online monitor, with a guarded offline update loop',fontsize=17,weight='bold')
    ax.text(.2,4.85,'The driver retains all vehicle controls. Idle RGB stays in a bounded RAM buffer.',fontsize=11,color='#536474')
    ax.text(.3,.32,'Online inputs: RGB and predictions only. No simulator weather, clock or GT masks.',fontsize=10,color='#536474')
    export(fig,'01_pipeline')
    # Full long-arm trajectories are explicitly development, not test results.
    complete=evidence('reports/long_adaptation_complete.json')
    base=latest_metrics(load(s/'runs/parent_latest'))
    fig,axes=plt.subplots(1,2,figsize=(12,4.1));colors={'GTEnv3072':'#df8e2f','GP3072':'#226eb5','Random3072':'#687987'}
    trajectories={}
    for arm in complete['records']:
        rows=arm['candidates'];steps=[v['step']for v in rows]
        metrics=[latest_metrics(load(Path(v['run'])/'eval_latest'))for v in rows]
        trajectories[arm['arm']]=[dict(step=t,**m)for t,m in zip(steps,metrics)]
        label={'GTEnv3072':'GT-guided (oracle intervention)','GP3072':'GP-selected','Random3072':'Random-selected'}[arm['arm']]
        axes[0].plot(steps,[v['supported_road_macro_iou']for v in metrics],'-o',color=colors[arm['arm']],label=label)
        axes[1].plot(steps,[100*v['near_supported_error_rate']for v in metrics],'-o',color=colors[arm['arm']],label=label)
    axes[0].axhline(base['supported_road_macro_iou'],ls='--',color='#ad3e45',label='Parent r2');axes[1].axhline(base['near_supported_error_rate']*100,ls='--',color='#ad3e45')
    for ax in axes:ax.set_xlabel('Optimizer steps');ax.grid(alpha=.18)
    axes[0].set_ylabel('Supported road-macro IoU ↑');axes[1].set_ylabel('Near-field supported error rate (%) ↓');axes[0].legend(fontsize=8)
    fig.suptitle('Latest development: matched training budgets',weight='bold');fig.text(.5,-.02,'1,152 frames / three fixed roads; raw PNG; one training seed. Objective changes also improve replay-only control.',ha='center',fontsize=9)
    fig.tight_layout();export(fig,'02_development_training');records['development']=dict(parent=base,trajectories=trajectories)
    pilots=evidence('reports/neural_pilots_complete.json');pilot_values=[]
    for item in pilots['records']:
        pilot_values.append(dict(name=item['name'],**latest_metrics(load(Path(item['run'])/'eval_latest'))))
    pilot_values.append(dict(name='ReplayOnly_alpha0.5',**latest_metrics(load(s/'runs/ReplayOnlyCumulative2000/eval_latest'))))
    labels=[v['name'].replace('Alpha09','alpha=0.9').replace('Alpha05','alpha=0.5').replace('_New','\nnew/batch=').replace('ReplayOnly_alpha0.5','Replay only\nalpha=0.5')for v in pilot_values]
    fig,axes=plt.subplots(1,2,figsize=(13,4.2));palette=['#a5b4c3'if'09'in v['name']else'#226eb5'for v in pilot_values];palette[-1]='#df8e2f'
    for ax,field,multiplier,ylabel in [(axes[0],'supported_road_macro_iou',1,'Supported road-macro IoU ↑'),(axes[1],'near_supported_error_rate',100,'Near supported-error rate (%) ↓')]:
        ax.bar(labels,[v[field]*multiplier for v in pilot_values],color=palette)
        ax.axhline(base[field]*multiplier,ls='--',color='#ad3e45',label='Parent r2');ax.set_ylabel(ylabel);ax.tick_params(axis='x',labelsize=8);ax.legend(fontsize=8)
    fig.suptitle('Loss and new/replay batch diagnostics: 2,000 steps',weight='bold')
    fig.text(.5,-.025,'Latest Dev, raw PNG. Same parent and 3,072-row GT-guided bank; replay-only adds no new rows. This is distinct from the 18k-step selector comparison.',ha='center',fontsize=8)
    fig.tight_layout();export(fig,'08_loss_replay_diagnostics');records['development_pilots']=pilot_values
    neural=evidence('confirmation/neural_confirmation.json');review=evidence('confirmation/review_assessment/summary.json');decision=evidence('confirmation/adoption_decision.json')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.2));bm,cm=neural['parent'],neural['selected']
    labels=['Parent r2','Dev-chosen child'];colors2=['#8798a9','#226eb5']
    for ax,vals,title,ylabel in [(axes[0],[bm['supported_road_macro_iou'],cm['supported_road_macro_iou']],'Whole-image lane quality','Supported road-macro IoU ↑'),(axes[1],[bm['near_supported_error_rate']*100,cm['near_supported_error_rate']*100],'Near-field review target','Supported error rate (%) ↓')]:
        bars=ax.bar(labels,vals,color=colors2,width=.55);ax.set_title(title,fontsize=12);ax.set_ylabel(ylabel);ax.set_ylim(0,max(vals)*1.24)
        for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(vals)*.025,f'{value:.3f}'if ax is axes[0]else f'{value:.2f}%',ha='center')
    fig.suptitle('Prospective confirmation on newly collected segments',weight='bold');fig.text(.5,-.01,'576 frames / 72 conditions / three same-map roads; paired JPEG90 approximation. Dev winner is fixed before collection.',ha='center',fontsize=9)
    fig.tight_layout();export(fig,'03_fresh_neural_confirmation');records['neural_confirmation']=neural
    contrasts=neural['GP_vs_random_matched_neural_comparisons']
    fig,ax=plt.subplots(figsize=(8.2,4.3));steps=sorted(contrasts,key=int)
    for i,step in enumerate(steps):
        value=contrasts[step];lo,hi=value['paired_condition_bootstrap']['interval95']
        ax.vlines(i,lo*100,hi*100,color='#226eb5',lw=2)
        ax.hlines([lo*100,hi*100],i-.07,i+.07,color='#226eb5')
        ax.scatter([i],[value['GP_minus_random_road_macro_iou']*100],s=60,color='#226eb5',zorder=3)
    ax.axhline(0,color='#89949e',ls='--');ax.set_xticks(range(len(steps)),[f'{int(v):,} steps'for v in steps]);ax.set_xlim(-.5,len(steps)-.5)
    ax.set_ylabel('GP − random lane IoU (percentage points)');ax.set_title('Matched neural updates: selection effect',weight='bold',pad=14)
    fig.text(.5,-.025,'Same parent, objective, seed, replay and condition counts. Paired weather/hour-block intervals within fixed roads; one training seed.',ha='center',fontsize=8)
    fig.tight_layout();export(fig,'07_matched_GP_random')
    name='selected_GP';result=review['results'][name]
    keys=['selected_GP','selected_RF'];keys=[k for k in keys if k in review['results']]
    labels=['Random (100 draws)']+[{'selected_GP':'Selected GP','parent_GP':'Parent GP','selected_RF':'RF diagnostic'}[k]for k in keys]
    values=[result['random100_mean']['utility_recall']*100]+[review['results'][k]['review']['utility_recall']*100 for k in keys]
    labels.append('GT-only upper bound');values.append(result['windowed_GT_oracle_upper']['metrics']['utility_recall']*100)
    fig,ax=plt.subplots(figsize=(8.4,4.3));bars=ax.bar(labels,values,color=['#a8b1ba']+['#226eb5'if'GP'in k else'#df8e2f'for k in keys]+['#c2ccd4'],width=.6);bars[-1].set_hatch('//')
    ax.set_ylabel('Weighted supported-error recall (%) ↑');ax.set_ylim(0,max(values)*1.25);ax.set_title('Error recovery under the same 10% review budget',weight='bold',pad=16)
    for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+max(values)*.025,f'{v:.2f}%',ha='center')
    fig.text(.5,-.025,'Same perception for GP/RF/random. GT-only upper bound knows the targets and omits forced audit slots; it is not deployable.',ha='center',fontsize=8)
    fig.tight_layout();export(fig,'04_fresh_review');records['review_confirmation']={k:{field:v[field] for field in ['quality_kind','error_kind','quality_columns','error_columns','supported_quality_road_macro_MAE','supported_interval90_road_macro_coverage','review','random100_mean','error_population','windowed_GT_oracle_upper','gates']}for k,v in review['results'].items()}
    predpath=s/'confirmation/review_assessment'/(name+'_predictions.npz')
    with np.load(predpath)as z:pred={k:z[k]for k in z.files}
    freeze=evidence('protocol/confirmation_models_policy_frozen.json');candidate=next(v for v in freeze['review_candidates']if v['name']==name)
    with np.load(candidate['pack'])as z:counts=z['counts'].sum(1)
    eligible=counts[:,0]+counts[:,2]>=50;truth=counts[:,0]/np.maximum(counts.sum(1),1)
    fig,ax=plt.subplots(figsize=(5.5,5));ax.scatter(truth[eligible],pred['estimated_iou'][eligible],s=12,alpha=.45,color='#226eb5',edgecolors='none');ax.plot([0,1],[0,1],'--',color='#8b929a')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='GT whole-image lane IoU',ylabel='GP estimated whole-image IoU',title='Fresh supported-GT frames')
    ax.text(.04,.95,'Road-macro MAE = %.4f'%result['supported_quality_road_macro_MAE'],transform=ax.transAxes,va='top');fig.tight_layout();export(fig,'05_GP_quality_scatter')
    if a.drive:
        d=read(a.drive/'completion.json');trace=[json.loads(v)for v in (a.drive/'control.jsonl').read_text().splitlines()]
        fig,axes=plt.subplots(2,1,figsize=(11,5.3),sharex=True);t=[v['elapsed']for v in trace]
        axes[0].plot(t,[v['speed_mps']*3.6 for v in trace],color='#226eb5',lw=1);axes[0].set_ylabel('Speed (km/h)');axes[1].plot(t,[v['cte_m']for v in trace],color='#df8e2f',lw=1);axes[1].set_ylabel('Cross-track error (m)');axes[1].set_xlabel('Time from continuous-drive start (s)')
        fig.suptitle('Measured continuous simulator drive',weight='bold');fig.tight_layout();export(fig,'06_smooth_drive');records['actual_drive']=d
    development=evidence('review_selected/development_assessment/summary.json')['results']
    order=['GP_core','GP_support','RF_core','RF_support']
    chosen=freeze['perception_models']['selected']['perception_identity']
    if any(development[name]['perception_identity']!=chosen for name in order):
        raise ValueError('feature-view plot belongs to a different neural version')
    labels=[('GP'if name.startswith('GP')else'RF')+str(development[name]['error_columns'])for name in order]
    colors=['#91b5d7','#226eb5','#edc28d','#df8e2f']
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,values,title in [(axes[0],[development[name]['review']['utility_recall']*100 for name in order],'Weighted supported-error recall'),(axes[1],[development[name]['review']['near_review']['recall']*100 for name in order],'Near-field supported-error recall')]:
        bars=ax.bar(labels,values,color=colors,width=.65);ax.set_title(title,fontsize=12);ax.set_ylabel('Recall at 10% budget (%) ↑');ax.set_ylim(0,max(values)*1.22)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+max(values)*.025,f'{value:.1f}%',ha='center',fontsize=10)
    fig.suptitle('Latest Dev: core vs support-aware review inputs',weight='bold')
    fig.text(.5,-.025,'Same Dev-chosen perception and targets. Labels show exported review columns; RF support64 preserves the fitted69-column function. Group evidence, not individual-feature causality.',ha='center',fontsize=8)
    fig.tight_layout();export(fig,'09_development_feature_views')
    records['development_feature_views']={name:{k:development[name][k]for k in ['quality_columns','error_columns','review']}for name in order}
    (o/'figure_data.json').write_text(json.dumps(dict(source_sha256=sha256_file(Path(__file__)),evidence_sha256=sources,data=records,scope='English static figures from sealed evidence; original data and private map IDs remain outside the repository.'),indent=2,allow_nan=False)+'\n')
    print('FIGURES',o,flush=True)


if __name__=='__main__':main()

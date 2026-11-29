"""Render matched final-cycle evidence as presentation-sized scientific figures."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common.bridge import sha256_file
from quality_estimation.review_targets import support_aware_targets


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['freeze','neural','review','decision','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    try:from .report import validate
    except ImportError:from report import validate
    freeze,neural,review,decision=validate(a.freeze,a.neural,a.review,a.decision)
    if a.output.exists():raise ValueError('preserve an earlier figure set')
    a.output.mkdir(parents=True);artifacts={}
    def save(fig,name):
        for extension in ['png','svg']:
            path=a.output/(name+'.'+extension);fig.savefig(path,dpi=100)
            artifacts[path.name]=dict(sha256=sha256_file(path),width=1600,height=900)
        plt.close(fig)
    plt.rcParams.update({'font.size':15,'axes.titlesize':20,'axes.labelsize':16,
        'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    updates=['RF3072','GP3072','Random3072']
    names=(['baseline_v6']if'baseline_v6'in neural['scores']else[])+['parent_r2']+updates
    labels={'baseline_v6':'Original v6 (EMA)','parent_r2':'Existing r2',
        'RF3072':'RF-selected +3,072','GP3072':'GP-selected +3,072','Random3072':'Random +3,072'}
    colors={'baseline_v6':'#a95350','parent_r2':'#657385','RF3072':'#178282','GP3072':'#5368b6','Random3072':'#bb8857'}
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    values=[neural['scores'][name]['marked_macro']for name in names]
    bars=axes[0].bar([labels[n]for n in names],values,color=[colors[n]for n in names]);axes[0].bar_label(bars,fmt='%.4f',padding=4)
    axes[0].set(title='Matched perception endpoints',ylabel='Marked-link macro lane IoU',ylim=(0,1))
    axes[0].tick_params(axis='x',labelrotation=20)
    for name in updates:
        before=neural['scores']['parent_r2']['marked_by_segment'];after=neural['scores'][name]['marked_by_segment']
        roads=sorted(before);deltas=[after[k]-before[k]for k in roads]
        axes[1].plot(range(len(roads)),deltas,'o-',label=labels[name],color=colors[name])
    axes[1].axhline(0,color='#777777',lw=1);axes[1].set_xticks(range(len(roads)),['Marked link '+str(i+1)for i in range(len(roads))])
    axes[1].set(title='Gain versus r2 on the same frames',ylabel='Lane IoU change');axes[1].legend(loc='best')
    fig.suptitle('Original baseline and matched updates: balanced conditions, full replay, one seed',fontsize=21)
    save(fig,'01_matched_perception_endpoints')
    candidates=review['results'];order=[v for v in ['primary','GP_only','RF_only','parent_r2','previous_runtime']if v in candidates]
    short={'primary':'Preselected primary','GP_only':'GP family control','RF_only':'RF family control','parent_r2':'Parent refit','previous_runtime':'Previous runtime'}
    positions=np.arange(len(order));tick=[short[n]for n in order]
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    values=[candidates[n]['supported_quality_macro_mae']for n in order]
    bars=axes[0].bar(tick,values,color=['#178282','#5368b6','#bb8857','#657385','#a95350'][:len(order)])
    axes[0].bar_label(bars,fmt='%.4f',padding=4);axes[0].set(title='Supported-link whole-frame IoU error',ylabel='Macro MAE (IoU scale)')
    values=[candidates[n]['supported_interval90_macro_coverage']for n in order]
    bars=axes[1].bar(tick,values,color='#5368b6');axes[1].bar_label(bars,fmt='%.3f',padding=4)
    axes[1].axhline(.9,color='#777777',ls='--',label='Nominal 90%');axes[1].axhline(.8,color='#b95850',ls=':',label='Frozen acceptance floor')
    axes[1].set(title='Calibrated interval transfer',ylabel='Observed 90% interval coverage',ylim=(0,1.08));axes[1].legend()
    for ax in axes:ax.tick_params(axis='x',labelrotation=20)
    fig.suptitle('Identity-bound review heads on new same-map links; controls never replace the primary',fontsize=20)
    save(fig,'02_quality_and_interval_transfer')
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    score=[candidates[n]['review']['utility_road_macro']for n in order]
    random=[candidates[n]['random100_mean']['utility_road_macro']for n in order]
    axes[0].bar(positions-.18,score,.36,label='Frozen policy',color='#178282')
    axes[0].bar(positions+.18,random,.36,label='100 matched random draws',color='#bb8857')
    axes[0].set_xticks(positions,tick);axes[0].set(title='Supported-error data review',ylabel='Road-macro utility recall');axes[0].legend()
    selected=[candidates[n]['review']['near_review']['selected_events']for n in order]
    bounds=[candidates[n]['review']['near_review']['window_only_event_upper_bound']for n in order]
    axes[1].bar(positions,bounds,color='#e1e5eb',label='Window-only oracle bound')
    axes[1].bar(positions,selected,color='#5368b6',label='Near errors retrieved')
    for i,n in enumerate(order):
        near=candidates[n]['review']['near_review'];axes[1].text(i,max(bounds[i],selected[i])+1,
            str(selected[i])+'/'+str(near['event_rows'])+' errors',ha='center',fontsize=11)
    axes[1].set_xticks(positions,tick);axes[1].set(title='Near errors and finite review budget',ylabel='Frames');axes[1].legend()
    axes[1].set_ylim(0,max(1,max(bounds),max(selected))*1.35)
    for ax in axes:ax.tick_params(axis='x',labelrotation=20)
    fig.suptitle(str(review['window'])+'-frame windows / '+str(round(review['budget_fraction']*100))+'% review budget',fontsize=22)
    save(fig,'03_windowed_data_review')
    result=candidates['primary'];context=result['environment'];matrix=np.asarray(context['classifier']['weather']['confusion_matrix'])
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    image=axes[0].imshow(matrix,cmap='Blues');weather=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']
    axes[0].set_xticks(range(6),weather,rotation=35);axes[0].set_yticks(range(6),weather)
    for y,x in np.ndindex(matrix.shape):axes[0].text(x,y,str(matrix[y,x]),ha='center',va='center',color='white'if matrix[y,x]>matrix.max()*.6 else'#14243b')
    axes[0].set(title='RGB weather classifier (BA '+format(context['classifier']['weather']['balanced_accuracy'],'.3f')+')',xlabel='Predicted weather',ylabel='SDK capture preset')
    counts=context['cluster_counts'];axes[1].bar(range(len(counts)),counts,color='#178282')
    axes[1].set(title='Frozen RGB environment clusters',ylabel='Confirmation frames',
        xlabel='Fit-derived cluster ID / '+context['method']+'\nCluster weather BA '+format(context['cluster_semantic']['weather']['balanced_accuracy'],'.3f')+
        ' / cluster-weather AMI '+format(context['cluster_ami']['weather'],'.3f')+' / OOD '+format(context['ood_fraction'],'.3f'))
    fig.suptitle('Environment context is inferred from RGB; SDK metadata is evaluation-only',fontsize=21)
    save(fig,'04_environment_context')
    candidate=next(v for v in freeze['review_candidates']if v['name']=='primary')
    path=Path(candidate['pack']);predpath=a.review.parent/'primary_predictions.npz'
    if sha256_file(predpath)!=result['predictions_sha256'] or sha256_file(path)!=result['source_pack_sha256']:
        raise ValueError('quality figure source changed after assessment')
    with np.load(path)as z:target=support_aware_targets(z['counts'])['whole_frame_iou'];hours=z['hour'].copy();ids=z['ids'].tolist()
    with np.load(predpath)as z:
        if z['ids'].tolist()!=ids:raise ValueError('quality figure pairs different source frames')
        pred=z['estimated_iou'].copy()
    valid=np.isfinite(target);fig,ax=plt.subplots(figsize=(16,9),layout='constrained')
    scatter=ax.scatter(target[valid],pred[valid],c=hours[valid],cmap='viridis',s=22,alpha=.6)
    ax.plot([0,1],[0,1],color='#777777',ls='--');ax.set(xlabel='Offline whole-frame lane IoU',ylabel='Estimated whole-frame IoU',
        title='Preselected primary quality head: fresh confirmation (JPEG90 approximation)',xlim=(0,1),ylim=(0,1))
    fig.colorbar(scatter,ax=ax,label='SDK capture hour (diagnostic label only)');save(fig,'05_quality_scatter')
    # These are post-freeze diagnostics, not a new uncertainty-based selector.
    gp=candidates['GP_only'];candidate=next(v for v in freeze['review_candidates']if v['name']=='GP_only')
    predpath=a.review.parent/'GP_only_predictions.npz';path=Path(candidate['pack'])
    if sha256_file(predpath)!=gp['predictions_sha256'] or sha256_file(path)!=gp['source_pack_sha256']:
        raise ValueError('uncertainty figure source changed after assessment')
    with np.load(path)as z:
        target=support_aware_targets(z['counts']);ids=z['ids'].tolist()
    with np.load(predpath)as z:
        if z['ids'].tolist()!=ids:raise ValueError('uncertainty figure population differs')
        sd=z['utility_latent_sd'].copy();estimate=z['utility_raw_mean'].copy()
    near=target['near'];far=target['far']
    retained=(near['gt_pixels']>=50)&(near['predicted_pixels']>=50)&~near['error']
    groups=[near['error']|target['offroad']['false_positive'],retained&far['error'],target['review_utility']==0]
    labels=['Near/offroad\nerror','Near retained,\nfar error','No supported\nerror']
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    present=[i for i,mask in enumerate(groups)if mask.any()]
    if present:
        axes[0].boxplot([sd[groups[i]]for i in present],positions=present,showfliers=False)
    axes[0].set_xticks(range(3),[label+'\n(n='+str(int(mask.sum()))+')'for label,mask in zip(labels,groups)])
    axes[0].set(title='GP utility uncertainty by offline error pattern',ylabel='Latent utility standard deviation',ylim=(0,None))
    axes[1].scatter(sd,np.abs(estimate-target['review_utility']),s=18,alpha=.4,color='#5368b6')
    axes[1].set(title='Uncertainty versus realized utility residual',xlabel='Latent utility standard deviation',
        ylabel='Absolute utility prediction error')
    auc=gp['uncertainty']['near_error_auc']
    axes[1].text(.02,.98,'Near-error AUC of SD: '+('undefined'if auc is None else format(auc,'.3f'))+
        '\nSD is not an error probability.',transform=axes[1].transAxes,va='top')
    fig.suptitle('Frozen GP family control: uncertainty diagnostic, no threshold retuning',fontsize=21)
    fig.supxlabel('Groups can overlap; boxes omit outlier markers. Image bands and offline errors are not physical visibility labels.',fontsize=13)
    save(fig,'06_gp_uncertainty_diagnostic')
    manifest=dict(version='final-cycle-figures-1',artifacts=artifacts,source_sha256=sha256_file(Path(__file__)),
        inputs_sha256={key:sha256_file(path)for key,path in dict(freeze=a.freeze,neural=a.neural,review=a.review,decision=a.decision).items()},
        native_camera_raster_aspect='16:9; charts1600x900, case composites1280x720 are exported separately',
        controls_never_replace_primary=True)
    (a.output/'figures.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('FINAL FIGURES',len(artifacts),flush=True)


if __name__=='__main__':main()

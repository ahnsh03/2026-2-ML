"""Render descriptive figures from one completed frozen confirmation.

This tool cannot fit a model, adjust a threshold, or activate a runtime. Figure
receipts contain input hashes rather than private dataset paths.
"""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common.bridge import sha256_file
from quality_estimation.review_target_registry import targets_for_pack,normal_mask
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview


def read(path):return json.loads(Path(path).read_text())
def load(path):
    with np.load(path,allow_pickle=False)as z:return {key:z[key]for key in z.files}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['assessment','pack','targets','bundle','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve evidence figures and receipts')
    r=read(a.assessment/'summary.json');model=SupportAwareReview(a.bundle)
    d,t=load(a.pack),load(a.targets)
    receipt=read(a.pack.with_suffix('.json'))
    validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.pack):raise ValueError('feature pack changed')
    if r['source_feature_pack_sha256']!=sha256_file(a.pack)or r['target_pack_sha256']!=sha256_file(a.targets):
        raise ValueError('figures require the completed assessment inputs')
    pred=load(a.assessment/'primary_predictions.npz')
    if not np.array_equal(d['ids'],pred['ids'])or not np.array_equal(d['ids'],t['ids']):
        raise ValueError('figure membership differs from the assessment')
    target=targets_for_pack(t,'coherent_contrast02_band16_r1')
    normal=normal_mask(target);critical=target['error_targets'][:,[0,2]].any(1)
    a.output.mkdir(parents=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    files=[]
    def finish(fig,name):
        fig.tight_layout();path=a.output/(name+'.png');fig.savefig(path,dpi=180);plt.close(fig)
        files.append(dict(file=path.name,sha256=sha256_file(path)))

    hours=np.unique(d['hour']);groups=pred['environment_cluster'];labels=model.environment.spec['appearance_labels']
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.2))
    matrix=np.array([[((groups==g)&(d['hour']==h)).sum()for h in hours]for g in range(len(labels))])
    shares=matrix/np.maximum(1,matrix.sum(0,keepdims=True))
    im=axes[0].imshow(shares,vmin=0,vmax=1,aspect='auto',cmap='Blues')
    axes[0].set_xticks(range(len(hours)),hours);axes[0].set_yticks(range(len(labels)),labels)
    axes[0].set_xlabel('Simulator hour (evaluation only)');axes[0].set_title('Frozen RGB group shares within each hour')
    fig.colorbar(im,ax=axes[0],fraction=.04,label='Share of frames')
    for g,label in enumerate(labels):
        use=groups==g
        axes[1].scatter(pred['compact_descriptors'][use,0],pred['compact_descriptors'][use,1],s=12,alpha=.4,label=label)
    axes[1].set(xlabel='Hood brightness',ylabel='Upper-region brightness',title='RGB descriptors; no clock/weather input')
    axes[1].legend(fontsize=8);fig.suptitle('Prospectively frozen confirmation / appearance is not a clock label')
    finish(fig,'01_appearance_groups')

    fig,axes=plt.subplots(1,2,figsize=(12.8,5.2))
    for mask,label,color in [(normal,'Primary proxy-normal','#287a6e'),(critical,'Primary critical proxy','#bf4a45')]:
        use=mask&np.isfinite(d['y'])
        axes[0].scatter(d['y'][use],pred['estimated_iou'][use],s=14,alpha=.45,label=label,c=color)
    axes[0].plot([0,1],[0,1],c='0.5',ls='--',lw=1)
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Raw whole-image GT IoU',ylabel='GP estimated whole-image IoU',title='One scalar quality target / no ROI IoU online')
    axes[0].legend(fontsize=8)
    distributions=[pred['estimated_iou'][(groups==g)&normal]for g in range(len(labels))]
    axes[1].boxplot(distributions,showfliers=False)
    axes[1].set_xticks(range(1,len(labels)+1),labels)
    for g in range(len(labels)):
        cut=pred['effective_predicted_IoU_cutoff'][groups==g]
        axes[1].plot([g+.7,g+1.3],[np.median(cut)]*2,color='#bf4a45',lw=2)
    axes[1].set(ylim=(0,1),ylabel='GP estimated IoU',title='Normal predictions by group; red = median applied cut')
    fig.suptitle('GT is for evaluation only; primary normality is an engineering proxy')
    finish(fig,'02_quality_and_references')

    names=['legacy','same_GP_global','primary','fixed_0.7_same_support_guard','fixed_0.5_same_support_guard']
    titles=['Previous GP','Same GP / common','Selected reference','Fixed 0.7 / same rules','Fixed 0.5 / same rules']
    x=np.arange(len(names));fig,axes=plt.subplots(1,2,figsize=(12.8,5.2))
    for offset,key,label,color in [(-.19,'critical_recall','Critical recall','#287a6e'),(.19,'normal_request_rate','Normal request rate','#bf8c43')]:
        values=[r['results'][n]['pointwise']['overall'][key]for n in names]
        axes[0].bar(x+offset,values,.36,label=label,color=color)
    axes[0].legend(fontsize=8);axes[0].set(title='Pointwise requests',ylabel='Fraction',ylim=(0,1))
    axes[1].bar(x,[r['results'][n]['budget']['critical_road_macro_recall']for n in names],color='#476a9b')
    axes[1].set(title='Within-road 10% budget / macro critical recall',ylabel='Fraction',ylim=(0,1))
    for ax in axes:ax.set_xticks(x,titles,rotation=25,ha='right',fontsize=8)
    fig.suptitle('Identical labels and budgets; same-rule controls preserve support and GP guards')
    finish(fig,'03_selection_comparison')

    fig,axes=plt.subplots(1,2,figsize=(12.8,5.2))
    styles=[('legacy','Previous GP','#777777'),('same_GP_global','Same GP / common','#b78b45'),
            ('primary','Selected reference','#287a6e'),('fixed_0.7_same_support_guard','Fixed 0.7 / same rules','#bf4a45')]
    for name,label,color in styles:
        for ax,key,title in zip(axes,['normal_request_rate','critical_recall'],['Proxy-normal request rate','Critical-proxy recall']):
            values=[r['results'][name]['pointwise']['by_hour'][str(h)][key]for h in hours]
            ax.plot(range(len(hours)),[np.nan if v is None else v for v in values],marker='o',lw=1.4,label=label,c=color)
            ax.set_xticks(range(len(hours)),hours);ax.set(xlabel='Simulator hour (evaluation only)',ylim=(-.02,1.02),title=title)
    axes[0].legend(fontsize=8)
    fig.suptitle('Balanced condition grid; hour is never an online input')
    finish(fig,'04_hour_stratified_requests')

    # Simulator metadata stratifies a fixed result; it never selects a cutoff.
    common_pred=load(a.assessment/'same_GP_global_predictions.npz')
    if not np.array_equal(d['ids'],common_pred['ids']):
        raise ValueError('common-reference figure membership differs')
    request=pred['review_score']>=1;common_request=common_pred['review_score']>=1
    if int(request.sum())!=r['results']['primary']['pointwise']['overall']['selected']:
        raise ValueError('the compact figure requires the frozen score1 entry rule')
    weather=np.unique(d['weather']);joint=[]
    grids=[np.full((len(weather),len(hours)),np.nan)for _ in range(4)]
    for wi,w in enumerate(weather):
        for hi,h in enumerate(hours):
            take=(d['weather']==w)&(d['hour']==h);valid=take&np.isfinite(d['y'])
            norm=take&normal;err=take&critical
            if valid.any():
                grids[0][wi,hi]=np.median(d['y'][valid])
                grids[1][wi,hi]=np.median(pred['estimated_iou'][valid])
            if norm.any():
                grids[2][wi,hi]=request[norm].mean()
                grids[3][wi,hi]=request[norm].mean()-common_request[norm].mean()
            joint.append(dict(weather=int(w),hour=int(h),rows=int(take.sum()),
                raw_IoU_rows=int(valid.sum()),
                raw_IoU_median=float(grids[0][wi,hi])if valid.any()else None,
                estimated_IoU_median=float(grids[1][wi,hi])if valid.any()else None,
                normal_rows=int(norm.sum()),primary_normal_requests=int(request[norm].sum()),
                common_normal_requests=int(common_request[norm].sum()),
                critical_rows=int(err.sum()),primary_critical_requests=int(request[err].sum())))
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.2))
    weather_names=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']
    titles=['Median raw whole-image GT IoU','Median GP IoU / same GT-defined rows',
            'Proxy-normal request rate / selected policy','Normal requests: selected minus same-GP common']
    for n,(ax,values,title)in enumerate(zip(axes.flat,grids,titles)):
        cmap='coolwarm'if n==3 else('OrRd'if n==2 else'viridis')
        limit=(-1,1)if n==3 else(0,1)
        im=ax.imshow(np.ma.masked_invalid(values),vmin=limit[0],vmax=limit[1],cmap=cmap,aspect='auto')
        ax.set_xticks(range(len(hours)),hours);ax.set_yticks(range(len(weather)),[weather_names[int(w)]for w in weather])
        ax.set_title(title,fontsize=10);ax.set_xlabel('Simulator hour / evaluation only')
        for wi in range(len(weather)):
            for hi in range(len(hours)):
                v=values[wi,hi]
                label='--'if not np.isfinite(v)else(format(v,'.2f')if n<2 else format(v,'+.0%')if n==3 else format(v,'.0%'))
                color='white'if np.isfinite(v)and((n<2 and v<.5)or(n==2 and v>.5)or(n==3 and abs(v)>.6))else'black'
                ax.text(hi,wi,label,ha='center',va='center',fontsize=8,color=color)
        fig.colorbar(im,ax=ax,fraction=.03)
    fig.suptitle('Weather/time control grid / GT used only for fixed offline evaluation',fontsize=12)
    finish(fig,'05_weather_hour_grid')

    public_geometry={k:v for k,v in r['geometry'].items()if k!='historical_references'}
    public_geometry['historical_references']=[dict(asset_id=e['asset_id'],sha256=e['sha256'])for e in r['geometry']['historical_references']]
    public=dict(version='compact-environment-public-evidence-1',rows=r['rows'],conditions=r['conditions'],sites=r['sites'],
        frozen_utc=r['frozen_utc'],freeze_sha256=r['freeze_sha256'],
        assessment_sha256=sha256_file(a.assessment/'summary.json'),source_feature_pack_sha256=sha256_file(a.pack),
        target_pack_sha256=sha256_file(a.targets),bundle_manifest_sha256=sha256_file(model.root/'bundle_manifest.json'),
        perception_identity=model.identity,model_sha256=model.policy['model_sha256'],
        quality_columns=model.quality_columns,review_columns=model.error_columns,
        IoU_reference=model.iou_conditioning,
        results=r['results'],sensitivity=r['sensitivity'],quality=r['quality'],appearance_groups=r['appearance_groups'],
        weather_hour_grid=joint,
        weather_hour_grid_scope='Both top medians use the identical raw-GT-IoU-defined rows. Normal request rates use all primary proxy-normal rows, including legitimate empty-GT scenes. Simulator labels are evaluation metadata only.',
        geometry=public_geometry,decision=r['decision'],paired_bootstrap=r['paired_bootstrap'],
        environment=dict(k=model.environment.spec['k'],representation=model.environment.spec['representation'],
            ordered_features=model.environment.columns,descriptor_names=model.environment.spec['descriptor_names'],
            manifest_sha256=sha256_file(model.root/'environment/environment_manifest.json')),
        figures=files,source_sha256=sha256_file(Path(__file__)),
        scope=r['scope'],prediction_uses_GT=False,prediction_uses_simulator_clock_or_weather=False)
    (a.output/'results.json').write_text(json.dumps(public,indent=2,allow_nan=False)+'\n')
    model.verify_unchanged();print('DESCRIPTIVE EVIDENCE RENDERED',len(files),flush=True)


if __name__=='__main__':main()

"""Retain all retrospective moving-cohort endpoints, conditions and heads."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();p,o=a.study,a.output
    if o.exists():raise ValueError('Preserve previous exports')
    read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    r=read(p/'reports/comparison_complete_v1.json');lookup={x['name']:x['condition']for x in r['models']}
    o.mkdir(parents=True);(o/'figures').mkdir();(o/'tables').mkdir()
    delta=np.stack([np.array([[lookup[f'RareGPQuality_r{k}']['by_weather_hour'][f'{w}:{h}']-lookup[f'RareUniform_r{k}']['by_weather_hour'][f'{w}:{h}']for h in range(24)]for w in range(6)])for k in range(3)])
    if abs(float(delta.mean())-r['whole_grid_mean_IoU_gain'])>1e-12:raise ValueError('Official whole-grid contrast differs')
    names=['Sunny','Cloudy','Foggy','Storm*','Rainy*','Snowy']
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.2),constrained_layout=True)
    weather=delta.mean((0,2))*100
    axes[0].bar(range(6),weather,color=['#168c85'if x>=0 else'#c4706a'for x in weather])
    for k in range(3):axes[0].scatter(np.arange(6)+(k-1)*.09,delta[k].mean(1)*100,s=14,color='#344b62',alpha=.8)
    axes[0].axhline(0,color='#344b62',lw=.8);axes[0].set(xticks=range(6),xticklabels=names,ylabel='GP minus uniform (IoU pp)',title='All weather marginals; dots show paired replicates')
    limit=max(float(np.abs(delta.mean(0)).max()),.005)
    im=axes[1].imshow(delta.mean(0),cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    axes[1].set(xticks=range(0,24,2),yticks=range(6),yticklabels=names,xlabel='Simulator hour',title='Every weather/hour cell; no favorable subset')
    fig.colorbar(im,ax=axes[1],label='IoU difference',fraction=.025)
    fig.suptitle('Retrospective transfer: opened 2,160-frame moving/JPEG90 cohort',fontsize=13)
    fig.text(.5,-.04,'*Preset Storm/Rainy target. Same six fixed 128-mask rare-mixture descendants, three paired replicates.\n'
             'Already opened cohort; FP32 batch2 within this comparison. Supports neither a new untouched test nor a replacement for the new 432-frame primary.',ha='center',fontsize=8)
    for ext in ['png','svg']:fig.savefig(o/'figures'/f'10_opened_moving_transfer.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    endpoints=[];all_heads=[];verified=0
    for model in r['models']:
        name=model['name'];met=model['condition'];endpoints.append(dict(model=name,frames=2160,equal_condition_lane_IoU=met['primary_condition_macro_IoU'],**{f'weather_{w}':met['by_weather'][str(w)]for w in range(6)},**{f'hour_{h}':met['by_hour'][str(h)]for h in range(24)}))
        f=p/'models'/name/'per_frame.jsonl';assert sha(f)==model['per_frame_sha256'];data=[json.loads(s)for s in f.read_text().splitlines()if s.strip()];assert len(data)==2160
        for w in range(6):
            for h in range(24):
                cell=[x for x in data if x['weather']==w and x['hour']==h];assert len(cell)==15 and len({x['site']for x in cell})==3
                for head in ['lane','drivable','white','yellow','stopline']:
                    counts=np.asarray([x['counts'][head]for x in cell],np.int64);gt=counts[:,0]+counts[:,2];u=counts.sum(1);valid=gt>=50
                    values=np.divide(counts[:,0],u,out=np.zeros(len(u),float),where=u>0);site_means=[]
                    for site in sorted({x['site']for x in cell}):
                        mask=valid&np.array([x['site']==site for x in cell])
                        if mask.any():site_means.append(float(values[mask].mean()))
                    mean=float(np.mean(site_means))if site_means else None;pooled=counts.sum(0)
                    if head=='lane':
                        if mean is None or abs(mean-met['by_weather_hour'][f'{w}:{h}'])>1e-12:raise ValueError('Head CSV contradicts official equal-site metric')
                        verified+=1
                    all_heads.append(dict(model=name,weather=w,hour=h,head=head,frames=len(cell),supported_frames=int(valid.sum()),site_macro_supported_IoU=mean,pooled_pixel_IoU=float(pooled[0]/pooled.sum())if pooled.sum()else None,tp=int(pooled[0]),fp=int(pooled[1]),fn=int(pooled[2]),predicted_on_empty_GT_frames=int(((gt==0)&(counts[:,0]+counts[:,1]>0)).sum())))
    for name,data in [('opened_moving_endpoints.csv',endpoints),('opened_moving_all_heads_weather_hour.csv',all_heads)]:
        with(o/'tables'/name).open('w',newline='')as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    receipt=dict(version='opened-moving-complete-export-1',source_report_sha256=sha(p/'reports/comparison_complete_v1.json'),source_sha256=sha(Path(__file__)),head_condition_rows=len(all_heads),model_cell_equalities_verified=verified,all_seven_models_shown=True,already_opened_cohort=True)
    (o/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()

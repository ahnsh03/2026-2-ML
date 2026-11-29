"""Export paired real-GT figures, rejecting any prediction/GT alignment mismatch.

Fixed representative conditions and post-hoc largest/smallest gains are labeled
separately. Figures are illustrative; all numerical claims use the complete
prospectively frozen population, never the selected examples.
"""
from pathlib import Path
import argparse,json
import cv2,numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common.bridge import load_target_model,sha256_file
from quality_estimation.native import JpegNativeSamples
from quality_estimation.perception_identity import resolve_quality_perception
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.image_io import decoded_pixel_sha256


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','index','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--representative-hours',nargs=4,type=int,default=[13,6,21,5],
        help='Display hours for Sunny/Rainy/Snowy/Foggy; does not change source metadata or metrics')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve prior case figures')
    freeze=read(a.freeze);index=read(a.index);rows=index['confirmation']['rows'];ids=[r['sample_id']for r in rows]
    candidates={r['name']:r for r in freeze['review_candidates']};packs={}
    for name in ['parent_GP','selected_GP']:
        path=Path(candidates[name]['pack']);receipt=read(path.with_suffix('.json'))
        validate_pack_perception(receipt,candidates[name]['perception_identity'],'model_state_dict')
        if sha256_file(path)!=receipt['sha256']or receipt['index_sha256']!=sha256_file(a.index):raise ValueError('case source pack changed')
        with np.load(path)as z:packs[name]={k:z[k]for k in ['ids','counts','pixel_sha256','input_pixel_sha256']}
        if packs[name]['ids'].tolist()!=ids:raise ValueError('paired case membership differs')
    gt=packs['parent_GP']['counts'][:,:,0]+packs['parent_GP']['counts'][:,:,2]
    if not np.array_equal(gt,packs['selected_GP']['counts'][:,:,0]+packs['selected_GP']['counts'][:,:,2]):raise ValueError('case GT support differs')
    ious={name:pack['counts'].sum(1)[:,0]/np.maximum(pack['counts'].sum((1,2)),1)for name,pack in packs.items()}
    gain=ious['selected_GP']-ious['parent_GP'];valid=gt.sum(1)>=50;choices=[]
    first_road=sorted({r['site']for r in rows})[0]
    for weather_name,weather,hour in zip(['sunny','rainy','snowy','foggy'],[0,4,5,2],a.representative_hours):
        label=weather_name+'_h'+str(hour).zfill(2)
        part=[i for i,r in enumerate(rows)if r['site']==first_road and r['weather']==weather and r['hour']==hour]
        if not part:raise ValueError('predefined representative condition absent')
        choices.append((label,part[len(part)//2],'Fixed first-road midpoint in this weather/hour condition; no quality ranking.'))
    eligible=np.flatnonzero(valid)
    if not len(eligible):raise ValueError('no supported GT for illustrative extremes')
    for label,which in [('largest_gain',int(eligible[np.argmax(gain[eligible])])),('largest_regression'if gain[eligible].min()<0 else'smallest_gain',int(eligible[np.argmin(gain[eligible])]))]:
        choices.append((label,which,'Post-hoc illustrative extreme among supported frames; not a population score or a model-selection decision.'))
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    dataset=JpegNativeSamples(a.data_root,rows,90);profile=SpatialProfile.load();regions=profile.native[::2,::2]
    outputs={};records=[];a.output.mkdir(parents=True)
    palette=np.array([[0,0,0],[245,245,245],[255,205,20],[255,80,80]],np.uint8)
    cases={i:dataset[i]for _,i,_ in choices}
    def overlay(rgb,mask):
        image=rgb.copy();used=mask>0;image[used]=(.5*image[used]+.5*palette[mask[used]]).round().astype(np.uint8);return image
    for name,model_name in [('parent_GP','parent_r2'),('selected_GP','selected')]:
        run=freeze['perception_models'][model_name]['run'];checkpoint,identity,_=resolve_quality_perception(Path(run),None)
        loaded=load_target_model(checkpoint,torch.device(a.device),weights='model')
        if identity!=candidates[name]['perception_identity']:raise ValueError('case model differs from the frozen checkpoint')
        with torch.inference_mode():
            for i,item in cases.items():
                _,mark=loaded.model(torch.from_numpy(item['image'][None]).to(a.device));mask=mark.float().softmax(1).argmax(1)[0].cpu().numpy()[12:372].astype(np.uint8)
                target=item['target'][12:372];pred=np.isin(mask,[1,2]);truth=np.isin(target,[1,2])
                counts=np.stack([np.bincount(regions[m],minlength=9)for m in [pred&truth,pred&~truth,~pred&truth]],1)
                if not np.array_equal(counts,packs[name]['counts'][i]):raise ValueError('re-rendered masks differ from the scored RGB/GT pair')
                if item['pixel_sha256']!=packs[name]['pixel_sha256'][i]or item['input_pixel_sha256']!=packs[name]['input_pixel_sha256'][i]:raise ValueError('case image encoding changed')
                outputs[name,i]=mask
        del loaded
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'savefig.dpi':180})
    for number,(label,i,criterion)in enumerate(choices,1):
        item=cases[i];rgb=cv2.resize(item['rgb'],(640,360),interpolation=cv2.INTER_AREA);target=item['target'][12:372]
        panels=[rgb,palette[target],overlay(rgb,outputs['parent_GP',i]),overlay(rgb,outputs['selected_GP',i])]
        titles=['RGB / JPEG90 approximation','GT marking mask (from Semantic)','Parent r2 / IoU %.3f'%ious['parent_GP'][i],'Dev-chosen child / IoU %.3f'%ious['selected_GP'][i]]
        prefix=f'{number:02d}_{label}';directory=a.output/prefix;directory.mkdir()
        for name,image in [('rgb',rgb),('GT_mask',palette[target]),('GT_overlay',overlay(rgb,target)),('parent_prediction_mask',palette[outputs['parent_GP',i]]),('child_prediction_mask',palette[outputs['selected_GP',i]])]:
            if not cv2.imwrite(str(directory/(name+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)):raise OSError('case write failed')
        for shape,suffix,size in [((1,4),'wide',(18,3.5)),((2,2),'grid',(11,6.8))]:
            fig,axes=plt.subplots(*shape,figsize=size)
            for ax,image,title in zip(np.ravel(axes),panels,titles):ax.imshow(image);ax.set_title(title,fontsize=11);ax.axis('off')
            fig.suptitle(label.replace('_',' ').title()+' | child − parent IoU: %+.3f'%gain[i],weight='bold',fontsize=14)
            fig.text(.5,.015,'White / yellow: scored lane markings. Red: stopline, displayed separately and excluded from lane IoU.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.045,1,.93),h_pad=2.8,w_pad=.6);fig.savefig(a.output/(prefix+'_'+suffix+'.png'),bbox_inches='tight');plt.close(fig)
        records.append(dict(case=prefix,weather=rows[i]['weather'],hour=rows[i]['hour'],selection_criterion=criterion,source_RGB_sha256=rows[i]['expected_sha256']['rgb'],source_semantic_sha256=rows[i]['expected_sha256']['semantic'],decoded_original_pixel_sha256=item['pixel_sha256'],input_pixel_sha256=item['input_pixel_sha256'],parent_iou=float(ious['parent_GP'][i]),child_iou=float(ious['selected_GP'][i]),lane_GT_pixels=int(gt[i].sum()),all_nine_region_counts_match_scored_pack=True))
    (a.output/'case_evidence.json').write_text(json.dumps(dict(version='paired-real-GT-case-1',cases=records,source_freeze_sha256=sha256_file(a.freeze),source_index_sha256=sha256_file(a.index),source_pack_sha256={k:sha256_file(v['pack'])for k,v in candidates.items()if k in packs},perception_identity={k:v['perception_identity']for k,v in candidates.items()if k in packs},source_sha256=sha256_file(Path(__file__)),scope='Actual simulator RGB/GT and separately inferred masks, checked against complete scored ROI counts. Representative and post-hoc extremes are labeled; no synthetic GT or outcome-based retraining.'),indent=2,allow_nan=False)+'\n')
    print('PAIRED GT CASES',len(records),flush=True)


if __name__=='__main__':main()

"""Export true-GT cases in the exact encoded input/weights/backend of a pack.

Case choice is explicitly post-assessment illustration. It never modifies a
selector or adoption decision. Each four-panel composite is exactly16:9.
"""
from pathlib import Path
import argparse,json
import cv2,numpy as np,torch
from common.bridge import load_target_model,sha256_file
from quality_estimation.native import NativeSamples,JpegNativeSamples
from quality_estimation.perception_identity import resolve_quality_perception
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.spatial_identity import validate_pack_perception


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def write_image(path,value):
    if not cv2.imwrite(str(path),cv2.cvtColor(value,cv2.COLOR_RGB2BGR)):raise IOError('image write failed')


def choose_cases(data,maximum):
    t=support_aware_targets(data['counts']);near=t['near'];far=t['far'];used=set();chosen=[]
    retained=~near['error']&(near['gt_pixels']>=50)&(near['predicted_pixels']>=50)
    definitions=[('near_FN',near['false_negative'],data['counts'][:,[6,7],2].sum(1)),
        ('near_FP',near['false_positive'],data['counts'][:,[6,7],1].sum(1)),
        ('retained_near_far_error',retained&far['error'],data['counts'][:,[4,5],2].sum(1)),
        ('07h_retained_near',(data['hour']==7)&retained,t['whole_frame_iou']),
        ('sparse_no_supported_error',(t['whole_gt_pixels']<50)&(t['review_utility']==0),np.zeros(len(near['error'])))]
    for name,eligible,rank in definitions:
        options=[int(i)for i in np.flatnonzero(eligible)if int(i)not in used]
        if not options:continue
        i=max(options,key=lambda j:(float(rank[j]),str(data['ids'][j])))
        chosen.append((name,i));used.add(i)
        if len(chosen)>=maximum:break
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['pack','index','data-root','adaptation-run','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--key',default='confirmation');p.add_argument('--device',default='cuda')
    p.add_argument('--case-index',type=Path);p.add_argument('--max-cases',type=int,default=5)
    p.add_argument('--scope',default='Opened independent confirmation, post-assessment illustration')
    a=p.parse_args()
    if a.output.exists()or a.max_cases<1:raise ValueError('new output and positive case limit required')
    receipt=read(a.pack.with_suffix('.json'));checkpoint,identity,_=resolve_quality_perception(a.adaptation_run,None)
    validate_pack_perception(receipt,identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.pack)or receipt['index_sha256']!=sha256_file(a.index):raise ValueError('case provenance changed')
    with np.load(a.pack)as z:data={key:z[key]for key in z.files}
    rows=read(a.index)[a.key]['rows']
    if data['ids'].tolist()!=[row['sample_id']for row in rows]:raise ValueError('case input order differs')
    if a.case_index:
        source=read(a.case_index);lookup={str(value):i for i,value in enumerate(data['ids'])}
        chosen=[(case['case'],lookup[case['sample_id']])for case in source['cases']]
    else:chosen=choose_cases(data,a.max_cases)
    transform=receipt.get('rgb_input_transform',{'kind':'native'});selected=[rows[i]for _,i in chosen]
    if transform['kind']=='native':dataset=NativeSamples(a.data_root,selected)
    elif transform['kind']=='opencv_jpeg_roundtrip':dataset=JpegNativeSamples(a.data_root,selected,transform['quality'])
    else:raise ValueError('unknown case camera encoding')
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(a.device);model=load_target_model(checkpoint,device,weights='model')
    a.output.mkdir(parents=True);records=[]
    with torch.inference_mode():
        for j,(name,i)in enumerate(chosen):
            item=dataset[j]
            if item['pixel_sha256']!=str(data['pixel_sha256'][i]):raise ValueError('case source pixel differs')
            if 'input_pixel_sha256'in data and item.get('input_pixel_sha256',item['pixel_sha256'])!=str(data['input_pixel_sha256'][i]):raise ValueError('case encoded pixels differ')
            _,logits=model.model(torch.from_numpy(item['image'][None]).to(device))
            pred=np.isin(logits.float().softmax(1).argmax(1)[0,12:372].cpu().numpy(),[1,2])
            gt=np.isin(item['target'][12:372],[1,2]);tp=int((pred & gt).sum());fp=int((pred & ~gt).sum());fn=int((~pred & gt).sum())
            if data['counts'][i].sum(0).tolist()!=[tp,fp,fn]:raise ValueError('case raster differs from frozen TP/FP/FN counts')
            rgb=np.rint(item['image'][:,12:372].transpose(1,2,0)*255).astype(np.uint8)
            gt_image=np.zeros_like(rgb);gt_image[gt]=[0,220,255]
            prediction=np.zeros_like(rgb);prediction[pred]=[70,225,120]
            errors=(rgb.astype(float)*.5).astype(np.uint8);errors[pred & gt]=[60,190,90];errors[pred & ~gt]=[255,70,70];errors[~pred & gt]=[255,225,30]
            folder=a.output/name;folder.mkdir();panels=[rgb,gt_image,prediction,errors]
            for filename,image in zip(['rgb_model.png','gt.png','prediction.png','errors.png'],panels):write_image(folder/filename,image)
            write_image(folder/'rgb_native.png',item['rgb'])
            canvas=np.zeros((720,1280,3),np.uint8)
            for k,(image,title)in enumerate(zip(panels,['Encoded model view','True GT: white + yellow','Perception prediction','TP green / FP red / FN yellow'])):
                tile=image.copy();tile[:25]=0;cv2.putText(tile,title,(9,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                y,x=(k//2)*360,(k%2)*640;canvas[y:y+360,x:x+640]=tile
            write_image(folder/'four_panel_16x9.png',canvas)
            quality=tp/(tp+fp+fn)if tp+fp+fn else None
            records.append(dict(case=name,sample_id=str(data['ids'][i]),site=str(data['site'][i]),weather=int(data['weather'][i]),hour=int(data['hour'][i]),
                source_camera_hw=[720,1280],evaluation_raster_hw=[360,640],composite_hw=[720,1280],recommended_aspect_ratio='16:9; preserve proportions',
                perception_identity=identity,backend=str(device),rgb_input_transform=transform,source_pixel_sha256=item['pixel_sha256'],input_pixel_sha256=item.get('input_pixel_sha256',item['pixel_sha256']),
                true_gt_pixels=int(gt.sum()),tp=tp,fp=fp,fn=fn,recomputed_iou=quality,
                source_pack_sha256=sha256_file(a.pack),source_index_sha256=sha256_file(a.index),source_rgb_sha256=item['hashes']['rgb'],source_semantic_sha256=item['hashes']['semantic'],
                image_sha256={path.name:sha256_file(path)for path in folder.glob('*.png')},scope=a.scope+'; no selector/adoption changes or safety/visibility claim.'))
    save(a.output/'cases.json',dict(cases=records,source_sha256=sha256_file(Path(__file__)),case_index_sha256=sha256_file(a.case_index)if a.case_index else None,
        scope=a.scope+'; GT comes from native source Semantic, never perception output. Empty unions remain undefined.'))
    print('VERIFIED ENCODED TRUE-GT CASES',len(records),flush=True)


if __name__=='__main__':main()

"""Render checked held-out metrics and correctly paired RGB/GT/prediction cases."""
from pathlib import Path
import argparse
import csv
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common.bridge import sha256_file
from quality_estimation.image_io import decoded_pixel_sha256
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.tolerant_review import tolerant_targets


def load(path):
    with np.load(path)as z:return{k:z[k]for k in z.files}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['report','pack','targets','dense-masks','index','data-root','bundle','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve exported figures')
    report=json.loads(a.report.read_text());alias=report['selected_candidate']or'primary'
    if (sha256_file(a.pack)!=report['source_pack_sha256']or
        sha256_file(a.targets)!=report['source_dense_sha256']or
        sha256_file(a.bundle/'bundle_manifest.json')!=report['candidate_bundle_manifests'][alias]):
        raise ValueError('figures do not describe the assessed model/population')
    metadata=json.loads(a.targets.with_suffix('.json').read_text())
    if metadata['dense_source_sha256']!=sha256_file(a.dense_masks):raise ValueError('original dense masks differ')
    data=load(a.pack);dense=load(a.targets);bits=load(a.dense_masks)
    for key in ['ids','input_pixel_sha256','counts']:
        if not np.array_equal(data[key],dense[key])or not np.array_equal(data[key],bits[key]):
            raise ValueError('figure GT or RGB membership differs')
    rows=json.loads(a.index.read_text())['confirmation']['rows']
    if data['ids'].tolist()!=[r['sample_id']for r in rows]:raise ValueError('figure registry differs')
    a.output.mkdir(parents=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    labels={'legacy':'Previous GP gate','primary':'Conditional candidate','same_GP_global':'Same-GP common gate',
            'uniform_predicted_IoU_07_control':'Estimated IoU <0.7'}
    if 'same_GP_global'not in report['results']:labels['primary']='New common GP gate'
    names=[n for n in ['legacy','same_GP_global','primary','uniform_predicted_IoU_07_control']if n in report['results']]
    colors=['#a94848','#517ca5','#27957c','#939ba5'] if len(names)==4 else ['#a94848','#27957c','#939ba5']
    figure,axes=plt.subplots(1,2,figsize=(13.5,4.4),gridspec_kw={'width_ratios':[1,1.2]})
    recall=[report['results'][n]['fixed_budget']['overall']['critical_recall']for n in names]
    axes[0].bar(np.arange(len(names)),np.array(recall)*100,color=colors)
    axes[0].axhline(report['random']['critical_recall_mean']*100,ls='--',color='#555',label='Matched-budget random mean')
    axes[0].set(ylabel='Near/offroad target recall (%)',title='Same 10% frame budget',ylim=(0,105))
    axes[0].set_xticks(np.arange(len(names)),[labels[n]for n in names],rotation=16,ha='right')
    for i,v in enumerate(recall):axes[0].text(i,v*100+2,f'{v*100:.1f}',ha='center')
    axes[0].legend(loc='upper left',fontsize=8)
    x=np.arange(len(names));width=.35
    for offset,subset,color in [(-width/2,'night','#526c9c'),(width/2,'day','#e7b85c')]:
        values=[report['results'][n]['pointwise'][subset]['normal_false_request_rate']for n in names]
        values=np.array([np.nan if v is None else v for v in values])*100
        axes[1].bar(x+offset,values,width,label=subset.capitalize(),color=color)
        for xx,v in zip(x+offset,values):
            if np.isfinite(v):axes[1].text(xx,v+1.2,f'{v:.1f}',ha='center',fontsize=9)
    axes[1].set(title='Pointwise review requests on target-negative frames',ylabel='False review requests (%)',ylim=(0,110))
    axes[1].set_xticks(x,[labels[n]for n in names],rotation=16,ha='right');axes[1].legend()
    figure.suptitle('Frozen policies on held-out same-map quality locations',fontsize=14)
    figure.tight_layout(rect=(0,.08,1,.95))
    figure.text(.02,.02,f"N={report['rows']}; {report['conditions']} conditions; {report['roads']} roads. Target-negative does not certify full-image correctness or safety. Pointwise rates are not clip rates.",fontsize=8.5)
    for suffix in ['png','svg']:figure.savefig(a.output/('review_policy_comparison.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(figure)
    target=tolerant_targets(dense['stats_r1']);raw=support_aware_targets(data['counts'])
    critical=target['error_targets'][:,[0,2]].astype(bool).any(1);night=np.isin(data['hour'],[0,1,2,3,4,5,19,20,21,22,23])
    pred=load(a.report.parent/(alias+'_predictions.npz'));score=pred['normalized_review_score']
    figure,axes=plt.subplots(1,2,figsize=(12,4.2),sharey=True)
    for ax,take,title in zip(axes,[night,~night],['Night','Day / twilight']):
        take=take&np.isfinite(raw['whole_frame_iou'])
        for positive,color,label in [(False,'#527ca9','No near/offroad target'),(True,'#d16a3c','Target-positive')]:
            use=take&(critical==positive)
            ax.scatter(raw['whole_frame_iou'][use],score[use],s=24,alpha=.7,color=color,label=label)
        ax.axhline(1,color='#a63a45',ls='--',lw=1,label='Review entry')
        ax.axvline(.7,color='#999',ls=':',lw=1)
        ax.set(xlabel='Observed whole-image IoU (offline GT only)',title=title,xlim=(-.03,1.03))
    axes[0].set_ylabel('GT-free review score / effective entry');axes[1].legend(fontsize=8)
    figure.suptitle('Whole-image IoU and near-field review are different targets')
    figure.tight_layout()
    for suffix in ['png','svg']:figure.savefig(a.output/('IoU_and_review_target.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(figure)
    gate=json.loads((a.bundle/'review_conditioning.json').read_text())
    with(a.output/'context_thresholds.csv').open('w',newline='')as f:
        fields=['group','Cal_normal_rows','Cal_roads','eligible','raw_entry','global_raw_entry','common_near_override']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerow(dict(group='global_fallback',eligible=True,raw_entry=gate['global_entry_score'],
            Cal_normal_rows=gate.get('calibration_normal_rows'),Cal_roads=gate.get('calibration_normal_roads'),
            global_raw_entry=gate['global_entry_score'],common_near_override=gate['near_override_cutoff']))
        for group,value in gate['groups'].items():writer.writerow(dict(group=group,Cal_normal_rows=value['normal_rows'],
            Cal_roads=value['roads'],eligible=value['eligible'],raw_entry=value['entry_score'],
            global_raw_entry=gate['global_entry_score'],common_near_override=gate['near_override_cutoff']))
    junction=np.char.find(data['site'].astype(str),'junction')>=0;finite=np.isfinite(raw['whole_frame_iou']);used=set();cases=[]
    choices=[('night_target_negative_low_IoU',night&~critical&finite&(raw['whole_frame_iou']<.7)),
             ('night_target_positive',night&critical&finite),
             ('junction_target_negative',junction&~critical&finite),
             ('missed_target_positive',critical&(score<1)&finite)]
    for title,mask in choices:
        options=np.array([i for i in np.flatnonzero(mask)if i not in used])
        if not len(options):continue
        order=np.argsort(raw['whole_frame_iou'][options],kind='stable');i=int(options[order[len(order)//2]]);used.add(i);row=rows[i]
        path=a.data_root/row['image']
        if sha256_file(path)!=row['expected_sha256']['rgb']:raise ValueError('figure RGB bytes differ')
        if sha256_file(a.data_root/row['semantic'])!=row['expected_sha256']['semantic']:
            raise ValueError('figure source Semantic GT bytes differ')
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB);rgb=jpeg_roundtrip_rgb(rgb,90)
        if decoded_pixel_sha256(rgb)!=data['input_pixel_sha256'][i]:raise ValueError('figure model-input RGB differs')
        rgb=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
        gt=np.unpackbits(bits['gt_bits'][i]).reshape(360,640).astype(bool)
        prediction=np.unpackbits(bits['pred_bits'][i]).reshape(360,640).astype(bool)
        measured=[(gt & prediction).sum(),(prediction & ~gt).sum(),((~prediction) & gt).sum()]
        if measured!=data['counts'][i].sum(0).tolist():
            raise ValueError('GT/prediction figure pixel counts differ')
        canvas=np.full((465,1920,3),245,np.uint8)
        panels=[rgb,np.repeat((gt*255).astype(np.uint8)[...,None],3,2),np.repeat((prediction*255).astype(np.uint8)[...,None],3,2)]
        for j,im in enumerate(panels):
            canvas[40:400,j*640:(j+1)*640]=im
            cv2.putText(canvas,['RGB model input (JPEG90)','GT: white + yellow lane','Perception prediction (not GT)'][j],(j*640+12,427),cv2.FONT_HERSHEY_SIMPLEX,.65,(25,25,25),1,cv2.LINE_AA)
        cv2.putText(canvas,title.replace('_',' ')+' | IoU %.3f | review ratio %.3f | request %s'%(raw['whole_frame_iou'][i],score[i],score[i]>=1),
            (12,27),cv2.FONT_HERSHEY_SIMPLEX,.68,(25,25,25),1,cv2.LINE_AA)
        cv2.putText(canvas,'Radius1 review tolerance preserves all GT. Near/offroad target-negative does not establish full-image correctness or physical visibility.',
            (12,453),cv2.FONT_HERSHEY_SIMPLEX,.58,(25,25,25),1,cv2.LINE_AA)
        dest=a.output/(title+'.png');cv2.imwrite(str(dest),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        for suffix,image in zip(['RGB','GT','prediction'],panels):
            cv2.imwrite(str(a.output/(title+'_'+suffix+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        cases.append(dict(figure=dest.name,sample_id=row['sample_id'],choice='Median IoU in the named predefined category, without replacement',
            raw_GT_pixels=int(gt.sum()),prediction_pixels=int(prediction.sum()),raw_IoU=float(raw['whole_frame_iou'][i]),
            review_ratio=float(score[i]),target_positive=bool(critical[i]),source_RGB_sha256=sha256_file(path),
            source_semantic_sha256=row['expected_sha256']['semantic'],
            source_input_pixel_sha256=str(data['input_pixel_sha256'][i])))
    inventory={file.name:sha256_file(file)for file in a.output.iterdir()if file.is_file()}
    (a.output/'figures.json').write_text(json.dumps(dict(version='visibility-policy-figures-1',cases=cases,files=inventory,
        candidate_alias=alias,source_report_sha256=sha256_file(a.report),source_sha256=sha256_file(Path(__file__)),
        perception_identity=report['perception_identity'],case_images_are_not_human_visibility_annotations=True),indent=2,allow_nan=False)+'\n')
    print('CHECKED FIGURES SAVED',len(cases),'RGB/GT/prediction cases',flush=True)


if __name__=='__main__':main()

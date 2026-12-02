"""Export every head/site/condition and every completed retention endpoint."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();p,o=a.study,a.output
    if o.exists():raise ValueError('Preserve previous tables')
    read=lambda f:json.loads(f.read_text())
    rows=lambda f:[json.loads(s)for s in f.read_text().splitlines()if s.strip()]
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    report=read(p/'reports/fresh_assessment_complete_v1.json')
    families=[('v6',p/'confirmation/models'),('rare_stress',p/'rare_condition/confirmation'),
              ('prior_spatial',p/'spatial_confirmation/models'),('r3_objective',p/'r3_quality_objective/confirmation'),
              ('headroom',p/'headroom_coverage/confirmation')]
    official={'v6':{r['name']:r['condition']for r in report['models']}}
    for family,folder in [('rare_stress','rare_condition'),('r3_objective','r3_quality_objective'),('headroom','headroom_coverage')]:
        completed=p/folder/'reports/comparison_complete_v1.json'
        if completed.exists():
            official[family]={r['name']:r['condition']for r in read(completed)['models']}
    spatial=p/'spatial_confirmation/reports/comparison_complete_v1.json'
    if spatial.exists():official['prior_spatial']=read(spatial)['whole_frame']
    output=[];inputs={};checks=0
    for family,root in families:
        for f in sorted(root.glob('*/per_frame.jsonl')):
            data=rows(f);inputs[str(f.relative_to(p))]=sha(f)
            sites=sorted({r['site']for r in data})
            if len(data)!=432 or len(sites)!=3:raise ValueError('Expected full432-frame grid')
            indexed={(r['site'],r['weather'],r['hour']):r for r in data}
            if len(indexed)!=432:raise ValueError('Duplicate or incomplete site cells')
            lane=[]
            for site in sites:
                for w in range(6):
                    for h in range(24):
                        r=indexed[site,w,h]
                        for head in ['lane','drivable','white','yellow','stopline']:
                            tp,fp,fn=map(int,r['counts'][head]);gt=tp+fn;union=tp+fp+fn
                            value=tp/union if union else None
                            output.append(dict(study=family,model=f.parent.name,site=site,weather=w,hour=h,head=head,
                                frames=1,GT_pixels=gt,GT_supported=gt>=50,IoU=value,GT_supported_IoU=value if gt>=50 else None,
                                tp=tp,fp=fp,fn=fn,prediction_on_empty_GT=gt==0 and tp+fp>0))
                            if head=='lane':
                                if gt<50:raise ValueError('Primary lane support missing')
                                lane.append(value)
            met=official[family][f.parent.name]
            if abs(float(np.mean(lane))-met['primary_condition_macro_IoU'])>1e-12:
                raise ValueError('Site table contradicts reported equal-condition IoU')
            for w in range(6):
                for h in range(24):
                    values=[]
                    for site in sites:
                        tp,fp,fn=map(int,indexed[site,w,h]['counts']['lane'])
                        values.append(tp/(tp+fp+fn))
                    if abs(float(np.mean(values))-met['by_weather_hour'][f'{w}:{h}'])>1e-12:
                        raise ValueError('Site table contradicts reported condition cell')
            checks+=1
    retention=[]
    roots=[('v6',p/'runs','*/legacy_retention/summary.json'),('rare_stress',p/'rare_condition/runs','*/legacy/summary.json'),
           ('r3_objective',p/'r3_quality_objective/legacy','*/summary.json'),('headroom',p/'headroom_coverage/legacy','*/summary.json')]
    for family,root,pattern in roots:
        for f in sorted(root.glob(pattern)):
            data=read(f)['metrics'];model=f.parent.parent.name if family in ['v6','rare_stress']else f.parent.name
            inputs[str(f.relative_to(p))]=sha(f)
            per_frame=f.parent/'per_frame.jsonl'
            measured=rows(per_frame)
            inputs[str(per_frame.relative_to(p))]=sha(per_frame)
            for head in ['lane','drivable','white','yellow','stopline']:
                met=data[head]
                supported=sum(int(r['counts'][head][0])+int(r['counts'][head][2])>=50 for r in measured)
                if 'supported_rows'in met and supported!=met['supported_rows']:
                    raise ValueError('Retention support count contradicts summary')
                retention.append(dict(study=family,model=model,head=head,rows=met['rows'],supported_rows_GT50=supported,defined_rows=met['defined'],
                    pooled_pixel_IoU=met['pooled_pixel_iou'],mean_frame_IoU=met['mean_frame_iou'],tp=met['tp'],fp=met['fp'],fn=met['fn']))
    o.mkdir(parents=True)
    for name,data in [('all_studies_heads_sites_weather_hour.csv',output),('all_completed_legacy_retention.csv',retention)]:
        with(o/name).open('w',newline='')as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    receipt=dict(version='complete-condition-and-retention-tables-1',site_head_condition_rows=len(output),retention_rows=len(retention),
        primary_model_macro_equalities_verified=checks,source_sha256=sha(Path(__file__)),source_inputs_sha256=inputs,
        scope='Every completed model/head/site/weather/hour retained; raw inputs/full training memberships remain external. Class IoU without GT support is separately marked, not silently promoted to the primary metric.')
    (o/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items()if k!='source_inputs_sha256'}),flush=True)


if __name__=='__main__':main()

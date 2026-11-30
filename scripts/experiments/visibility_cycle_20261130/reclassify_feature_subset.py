"""Explicitly transition opened development data; never silently reuse holdouts."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
from common.bridge import sha256_file


def load(path):
    with np.load(path)as z:return {k:z[k]for k in z.files}


def transition(pack,dense,environment,index,schema,source_role,current_role,
               sites,exclude_sites,record,reason,output):
    if current_role not in ['quality_fit','development','calibration']:
        raise ValueError('explicit current fit/Dev/Cal role required')
    if source_role=='confirmation':
        raise ValueError('confirmation reclassification requires a separate opened-data workflow')
    if output.exists()or not reason or not record.is_file():
        raise ValueError('preserve transitions and bind a written reason/decision record')
    parent=json.loads(pack.with_suffix('.json').read_text())
    dr=json.loads(dense.with_suffix('.json').read_text())
    if (parent['sha256']!=sha256_file(pack)or parent['index_sha256']!=sha256_file(index)
            or parent['schema_sha256']!=sha256_file(schema)
            or dr['sha256']!=sha256_file(dense)or dr['perception_identity']!=parent['perception_identity']):
        raise ValueError('parent inputs, targets or model changed')
    rows=json.loads(index.read_text())[source_role]['rows']
    data=load(pack);targets=load(dense);hist=load(environment)
    if data['ids'].tolist()!=[r['sample_id']for r in rows]:
        raise ValueError('parent row membership/order differs')
    for key in ['ids','input_pixel_sha256']:
        if not np.array_equal(data[key],targets[key])or not np.array_equal(data[key],hist[key]):
            raise ValueError('parent labels or RGB context misaligned')
    if not np.array_equal(data['counts'],targets['counts']):
        raise ValueError('parent raw counts differ')
    keep=np.array([(not sites or r['site']in sites)and r['site']not in exclude_sites for r in rows])
    if not keep.any():raise ValueError('empty role transition')
    transitioned=[]
    for row in np.asarray(rows,dtype=object)[keep]:
        previous=row.get('adaptation_role',source_role)
        history=list(row.get('role_history',[]))+[dict(previous=previous,current=current_role,
            reason=reason,decision_record_sha256=sha256_file(record))]
        transitioned.append(dict(row,previous_adaptation_role=previous,adaptation_role=current_role,
            current_quality_role=current_role,role_history=history,
            previous_role_transition=row.get('role_transition'),role_transition=reason))
    output.mkdir(parents=True)
    newindex=output/'index.json'
    newindex.write_text(json.dumps({current_role:dict(
        simulator_release='Preserved source capture; explicit current quality role',rows=transitioned)},indent=2)+'\n')
    shutil.copyfile(schema,output/'schema.json')
    for label,values,metadata in [('features',data,parent),('dense',targets,dr),('environment',hist,{})]:
        selected={key:value if key=='columns'else value[keep] for key,value in values.items()}
        path=output/(label+'.npz');np.savez_compressed(path,**selected)
        receipt=dict(metadata,sha256=sha256_file(path),rows=int(keep.sum()),n=int(keep.sum()),
            index_sha256=sha256_file(newindex),schema_sha256=sha256_file(schema),
            perception_identity=parent['perception_identity'],
            role='calibration_only'if current_role=='calibration'else current_role,
            parent_source_role=source_role,current_role=current_role,
            role_transition_reason=reason,decision_record_sha256=sha256_file(record),
            source_sha256=sha256_file(Path(__file__)))
        path.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    provenance=dict(version='explicit-feature-role-transition-1',source_role=source_role,
        current_role=current_role,rows_available=len(rows),rows_selected=int(keep.sum()),
        reason=reason,record_sha256=sha256_file(record),raw_RGB_copies=0,
        parent_sha256={name:sha256_file(path)for name,path in dict(
            pack=pack,dense=dense,environment=environment,index=index,schema=schema).items()},
        new_index_sha256=sha256_file(newindex),source_sha256=sha256_file(Path(__file__)),
        scope='Reclassified samples are no longer held-out evidence for a model fitted on them.')
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (output/'_SUCCESS').write_text(sha256_file(output/'provenance.json')+'\n')
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','dense','environment','index','schema','record','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-role',required=True);p.add_argument('--current-role',required=True)
    p.add_argument('--sites',nargs='*',default=[]);p.add_argument('--exclude-sites',nargs='*',default=[])
    p.add_argument('--reason',required=True);a=p.parse_args()
    result=transition(**vars(a));print(json.dumps({k:result[k]for k in ['source_role','current_role','rows_selected']}))


if __name__=='__main__':main()

"""Verify sealed live/replay populations, batches, features and selections.

No GT is read and no model, policy or original session is changed.
The default requires byte-exact numerical reproduction on the same backend.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,math
import numpy as np
from quality_estimation.shadow_artifacts import verify_outputs

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def lines(p):return[json.loads(v)for v in p.read_text().splitlines()if v.strip()]
def directory(p):return p/'review'if(p/'review').is_dir()else p
def verify(live,replay):
    live=directory(live);replay=directory(replay)
    for root in [live,replay]:
        verify_outputs(root,require_sealed=True)
        run=read(root/'run.json')
        if (run['status']!='complete'or(root/'_SUCCESS').read_text().strip()!=sha(root/'run.json')
                or run['context_sha256']!=sha(root/'context.json')):
            raise ValueError('incomplete or altered session')
    c=[read(p/'context.json')for p in [live,replay]]
    for key in ['perception_identity','bundle_manifest_sha256','feature_columns','window','budget_fraction',
        'source_sha256','schema','camera','review_target_definition_sha256','review_target_binding','review_target_definition',
        'implementation_sha256','device','torch','numpy','opencv','runtime_hardware','runtime_rgb_transform','quality_training_rgb_input_transform']:
        if c[0].get(key)!=c[1].get(key):raise ValueError('different replay contract: '+key)
    if any(v['uses_ground_truth']or v['emits_vehicle_commands']or v['automatic_training_admission']for v in c):
        raise ValueError('observer contract includes GT, actuation or automatic admission')
    processed=[lines(p/'processed_rgb.jsonl')for p in [live,replay]]
    ids=[[row['sample_id']for row in rows]for rows in processed]
    if not ids[0]or len(set(ids[0]))!=len(ids[0])or ids[0]!=ids[1]:raise ValueError('different or duplicate processed IDs')
    if any(read(root/'run.json')['processed']!=len(ids[0])for root in [live,replay]):raise ValueError('completed population count differs')
    if processed[0]!=processed[1]:raise ValueError('processed RGB provenance differs')
    pred=[lines(p/'predictions.jsonl')for p in [live,replay]]
    if any([v['sample_id']for v in rows]!=ids[0]for rows in pred):raise ValueError('prediction population differs')
    deltas=[]
    def compare(a,b,path):
        if isinstance(a,dict):
            if not isinstance(b,dict)or a.keys()!=b.keys():raise ValueError('different keys: '+path)
            for key in a:compare(a[key],b[key],path+'.'+key)
        elif isinstance(a,list):
            if not isinstance(b,list)or len(a)!=len(b):raise ValueError('different lengths: '+path)
            for i,(x,y)in enumerate(zip(a,b)):compare(x,y,path+'.'+str(i))
        elif isinstance(a,bool):
            if type(b)is not bool or a!=b:raise ValueError('different boolean: '+path)
        elif isinstance(a,(float,int)):
            if not isinstance(b,(float,int))or isinstance(b,bool)or not math.isfinite(a)or not math.isfinite(b):raise ValueError('nonfinite or changed numeric type: '+path)
            deltas.append(abs(a-b))
        elif a!=b:raise ValueError('different value: '+path)
    for i,(a,b)in enumerate(zip(*pred)):
        for row in [a,b]:
            if (row['perception_identity']!=c[0]['perception_identity']
                    or row['rgb_sha256']!=processed[0][i]['expected_sha256']['rgb']
                    or row['uses_ground_truth']is not False or row['admission_approved']is not False):
                raise ValueError('prediction provenance/admission differs')
        compare({k:v for k,v in a.items()if k not in ['processed_utc','batch_seconds']},
            {k:v for k,v in b.items()if k not in ['processed_utc','batch_seconds']},str(i))
    with np.load(live/'features.npz',allow_pickle=False)as a,np.load(replay/'features.npz',allow_pickle=False)as b:
        if (set(a.files)!=set(b.files)or a['X'].shape!=b['X'].shape or a['X'].ndim!=2
                or a['X'].dtype!=b['X'].dtype or a['X'].dtype.kind!='f'
                or a['X'].shape!=(len(ids[0]),len(c[0]['feature_columns']))):raise ValueError('feature schema/shape/dtype differs')
        for key in ['ids','ordered_features']:
            if not np.array_equal(a[key],b[key]):raise ValueError('different feature '+key)
        if (a['ids'].tolist()!=ids[0]or a['ordered_features'].tolist()!=c[0]['feature_columns']
                or not np.isfinite(a['X']).all()or not np.isfinite(b['X']).all()):raise ValueError('invalid feature population or nonfinite values')
        feature_delta=float(np.max(abs(a['X'].astype(np.float64)-b['X'].astype(np.float64))))
        columns=int(a['X'].shape[1])
    candidates=[lines(p/'candidates.jsonl')for p in [live,replay]]
    for rows in candidates:
        for row in rows:
            if (row['sample_id']not in ids[0]or row['perception_identity']!=c[0]['perception_identity']
                    or row['uses_ground_truth']is not False or row['admission_approved']is not False):
                raise ValueError('candidate provenance/admission differs')
    numerical_delta=max(deltas,default=0.)
    if feature_delta!=0 or numerical_delta!=0 or candidates[0]!=candidates[1]:
        raise ValueError(f'exact replay differs: features={feature_delta}, predictions={numerical_delta}, candidates_exact={candidates[0]==candidates[1]}')
    files=['context.json','run.json','processed_rgb.jsonl','features.npz','predictions.jsonl','candidates.jsonl']
    return dict(status='passed',utc=datetime.now(timezone.utc).isoformat(),rows=len(ids[0]),feature_columns=columns,
        feature_max_difference=feature_delta,prediction_max_difference=numerical_delta,candidates_exact=True,
        candidate_rows=len(candidates[0]),modern_outputs_sealed=True,perception_identity=c[0]['perception_identity'],
        bundle_manifest_sha256=c[0]['bundle_manifest_sha256'],backend=dict(device=c[0]['device'],torch=c[0]['torch'],numpy=c[0]['numpy'],opencv=c[0]['opencv']),
        input_sha256={name:{f:sha(root/f)for f in files}for name,root in [('live',live),('replay',replay)]},
        source_sha256=sha(Path(__file__)),uses_ground_truth=False,emits_vehicle_commands=False,
        scope='Exact processed RGB population and inference batches on the same software/backend; this is reproducibility, not new accuracy evidence.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=verify(a.live,a.replay);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()

"""Freeze SDK-stratified GP admissions without reading candidate GT arrays."""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.spatial_identity import validate_pack_perception


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['index','pack','schema','bundle','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--per-condition',type=int,default=16)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve previously frozen GP admissions')
    if a.per_condition<1:raise ValueError('positive fixed condition quota required')
    index=json.loads(a.index.read_text());rows=next(iter(index.values()))['rows']
    model=SupportAwareReview(a.bundle)
    if model.error_kind!='GP':raise ValueError('GP training admissions require the GP review model')
    receipt=json.loads(a.pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.pack):raise ValueError('candidate feature pack changed')
    if receipt.get('rgb_input_transform')!=model.spec.get('training_rgb_input_transform'):
        raise ValueError('GP bank camera encoding differs from fitted review model')
    allowed=['ids','rgb','output','relations','uncertainty','morphology','pixel_sha256']
    with np.load(a.pack)as z:features={key:z[key]for key in allowed}
    if features['ids'].tolist()!=[r['sample_id']for r in rows]:raise ValueError('candidate row order changed')
    if features['pixel_sha256'].tolist()!=[r['pixel_sha256']for r in rows]:raise ValueError('candidate source pixels changed')
    schema=json.loads(a.schema.read_text())
    x=feature_matrix(features,schema,model.error_columns)
    means,_=model.errors.predict(x,observation=False)
    score=means@model.weights
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[(row['site'],row['weather'],row['hour'])].append(i)
    chosen=[];quotas=[]
    for condition,candidates in sorted(groups.items()):
        if len(candidates)<a.per_condition:raise ValueError('insufficient condition quota')
        order=sorted(candidates,key=lambda i:(-score[i],rows[i]['sample_id']))[:a.per_condition]
        chosen.extend(order)
        quotas.append(dict(site=condition[0],weather=condition[1],hour=condition[2],
            pool=len(candidates),admitted=len(order)))
    selected=[dict(rows[i],admission_approved=False,label_status='GT_verification_pending',
        admission_reason='GP review-mean ranking within fixed weather/hour/site quotas',
        selection_score=float(score[i]))for i in chosen]
    a.output.mkdir(parents=True)
    manifest=a.output/'rgb_admissions.jsonl'
    # The decision ledger excludes Semantic paths/hashes until the separate GT join.
    public_fields=['sample_id','image','view','site','weather','hour','xy','pixel_sha256','selection_score',
                   'admission_approved','label_status','admission_reason']
    manifest.write_text(''.join(json.dumps({k:r[k]for k in public_fields},allow_nan=False)+'\n'for r in selected))
    protocol=dict(version='latest-GP-RGB-bank-1',perception_identity=model.identity,
        bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),error_columns=len(model.error_columns),
        rows=len(rows),selected=len(chosen),conditions=quotas,per_condition=a.per_condition,
        source_pack_sha256=sha256_file(a.pack),source_index_sha256=sha256_file(a.index),
        implementation_sha256=sha256_file(Path(__file__)),selection_manifest_sha256=sha256_file(manifest),
        candidate_GT_arrays_loaded=False,candidate_Semantic_files_opened=False,
        GT_excluded_feature_pack_keys=['counts','y'],
        scope='Offline selector-blind replay on an already labeled local pool. Does not claim a prospective blinded annotation trial. Condition-quota bank budgets differ from10% online-review evaluation.')
    (a.output/'selection.json').write_text(json.dumps(protocol,indent=2,allow_nan=False)+'\n')
    # Separate, explicit post-freeze join: targets are still pending cache validation.
    (a.output/'GT_join_raw.jsonl').write_text(''.join(json.dumps(dict(rows[i],
        admission_approved=True,admission_reason='Offline frozen GP ranking; verify RGB+Semantic cache before training'),allow_nan=False)+'\n'for i in chosen))
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'selection.json')+'\n')
    print('GP bank frozen',len(chosen),'from',len(rows),'conditions',len(groups),flush=True)


if __name__=='__main__':main()

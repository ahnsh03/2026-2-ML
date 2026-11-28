"""Freeze matched RF/GP/random admissions, then attach reserved quality GT.

Exactly six chronological RGB frames per road/weather/hour stratum are first
reserved for quality fitting. All three neural banks exclude those frames and
use the same16-frame quota. The remaining1348 quality rows come from the old
quality-fitting population, balanced over its recorded site/weather/hour strata.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.perception_identity import load_adaptation,identity_from_adaptation


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def reserve_quality(strata,reserved=6,quota=16):
    remaining={};held=[]
    for key,values in sorted(strata.items()):
        indices=np.asarray(values,int)
        if len(indices)<reserved+quota:raise ValueError('insufficient condition support for disjoint quality/neural roles')
        chosen=indices[np.linspace(0,len(indices)-1,reserved).round().astype(int)]
        if len(np.unique(chosen))!=reserved:raise ValueError('duplicate quality reservation')
        held.extend(chosen.tolist());excluded=set(chosen.tolist())
        remaining[key]=[i for i in indices if i not in excluded]
    return remaining,np.asarray(held,int)


def balanced_old_rows(rows,count,seed=291129):
    buckets={}
    for i,row in enumerate(rows):buckets.setdefault((str(row['site']),int(row['weather']),int(row['hour'])),[]).append(i)
    if not 0<count<=len(rows):raise ValueError('invalid old quality row count')
    rng=np.random.default_rng(seed);queues={key:list(rng.permutation(values))for key,values in sorted(buckets.items())};chosen=[]
    while len(chosen)<count:
        for key in queues:
            if queues[key]and len(chosen)<count:chosen.append(int(queues[key].pop()))
    return np.asarray(sorted(chosen),int)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['study','reference-root','parent-run','old-quality-pack','old-quality-index']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();s=a.study;out=s/'bank_selection'
    if out.exists():raise ValueError('preserve existing admissions; never overwrite a bank')
    out.mkdir();path=s/'r2_packs/adaptation.npz';receipt=read(path.with_suffix('.json'))
    if sha256_file(path)!=receipt['sha256']:raise ValueError('candidate pack changed')
    identity=identity_from_adaptation(a.parent_run)
    if receipt['perception_identity']!=identity:raise ValueError('candidate perception identity differs')
    # No GT target arrays enter either reservation or neural ranking.
    with np.load(path)as z:data={k:z[k]for k in ['ids','rgb','output','relations','uncertainty','morphology','pixel_sha256']}
    schema=read(s/'r2_packs/schema.json');rows=read(s/'adaptation/registry/index_all.json')['adaptation']['rows']
    if data['ids'].tolist()!=[row['sample_id']for row in rows]:raise ValueError('candidate order differs')
    if len(set(data['ids']))!=len(rows)or len(set(data['pixel_sha256']))!=len(rows):raise ValueError('candidate duplicate pixels/IDs')
    _,_,parent=load_adaptation(a.parent_run)
    for field in ['sample_id','pixel_sha256']:
        candidate_values=data['ids']if field=='sample_id'else data['pixel_sha256']
        if set(candidate_values)&{row[field]for row in parent}:raise ValueError('parent-exposed candidate')
    strata={}
    for i,row in enumerate(rows):strata.setdefault((row['group'],int(row['weather']),int(row['hour'])),[]).append(i)
    if len(strata)!=192:raise ValueError('the frozen study requires192 conditions')
    eligible,held=reserve_quality(strata);assert len(held)==1152
    oldrows=read(a.old_quality_index)['quality_fit']['rows'];oldtake=balanced_old_rows(oldrows,1348)
    oldreceipt=read(a.old_quality_pack.with_suffix('.json'))
    if oldreceipt['sha256']!=sha256_file(a.old_quality_pack)or oldreceipt['perception_identity']!=identity:
        raise ValueError('old quality pack identity changed')
    with np.load(a.old_quality_pack)as z:oldids=z['ids'].copy();oldpixels=z['pixel_sha256'].copy()
    if oldids.tolist()!=[row['sample_id']for row in oldrows]:raise ValueError('old quality source order differs')
    # Early raw indices predate decoded-pixel hashes. Join only RGB identity
    # metadata from the already hash-verified aligned pack; never infer a hash.
    if any(row.get('pixel_sha256',str(pixel))!=str(pixel)for row,pixel in zip(oldrows,oldpixels)):
        raise ValueError('old quality source pixel identity differs')
    oldrows=[dict(row,pixel_sha256=str(pixel))for row,pixel in zip(oldrows,oldpixels)]
    newrows=[dict(rows[i],previous_role='adaptation',cohort='quality_fit',adaptation_role='quality_fit',
                 role_transition='Prospective RGB-only reservation excluded from every new neural bank.')for i in held]
    fitrows=[oldrows[i]for i in oldtake]+newrows
    for field in ['sample_id','pixel_sha256']:
        if len({row[field]for row in fitrows})!=2500:raise ValueError('quality fitting duplicate '+field)
    index=s/'protocol/quality_fit2500_mixed_index.json'
    save(index,dict(quality_fit=dict(rows=fitrows,simulator_release='MORAI26R1 new1152 + preserved historical1348')))
    reservation=s/'protocol/quality_fit_reservation_frozen.json'
    save(reservation,dict(created_utc=datetime.now(timezone.utc).isoformat(),uses_GT=False,uses_perception_scores=False,
        per_condition=6,new_rows=1152,old_rows=1348,index_sha256=sha256_file(index),
        quality_GT_join='After all neural admissions have been frozen',
        reserved_ids=data['ids'][held].tolist(),reserved_pixel_sha256=data['pixel_sha256'][held].tolist()))
    models={kind:SupportAwareReview(a.reference_root/sub,perception_identity=identity)
            for kind,sub in [('RF','primary'),('GP','GP_only')]}
    if(models['RF'].error_kind!='RF'or models['GP'].error_kind!='GP'
       or models['RF'].error_columns!=models['GP'].error_columns):raise ValueError('frozen family inputs differ')
    x=feature_matrix(data,schema,models['RF'].error_columns)
    featurepath=out/'rgb_perception_features_only.npz'
    np.savez_compressed(featurepath,ids=data['ids'],X=x,columns=models['RF'].error_columns)
    feature_digest=sha256_file(featurepath)
    weights=models['RF'].weights
    if not np.array_equal(weights,models['GP'].weights):raise ValueError('different error utilities')
    scores={}
    scores['RF']=np.column_stack([model.predict(x)for model in models['RF'].errors])@weights
    scores['GP']=models['GP'].errors.predict(x,observation=False)[0]@weights
    if not all(np.isfinite(value).all()for value in scores.values()):raise ValueError('nonfinite bank scores')
    allowed=['sample_id','image','view','pixel_sha256','weather','hour','group','parent_session_id','xy']
    rgbrows=[{key:row[key]for key in allowed if key in row}for row in rows]
    (out/'rgb_only_manifest.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in rgbrows))
    selected={arm:[]for arm in ['RF3072','GP3072','Random3072']}
    for key,values in sorted(eligible.items()):
        indices=np.asarray(values,int)
        for arm in selected:
            kind=arm.removesuffix('3072')
            if kind=='Random':
                seed=int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8],'little')
                take=np.random.default_rng(seed).permutation(indices)[:16]
            else:take=indices[np.lexsort((data['ids'][indices],-scores[kind][indices]))[:16]]
            for rank,i in enumerate(take):
                selected[arm].append(dict(rgbrows[int(i)],rank_within_condition=rank+1,selector=kind,
                    score=None if kind=='Random'else float(scores[kind][i]),quota=16,
                    selection_feature_sha256=feature_digest,uses_gt=False))
    for arm,admissions in selected.items():
        if len(admissions)!=3072 or len({row['sample_id']for row in admissions})!=3072:raise ValueError('bank count differs')
        if({row['sample_id']for row in admissions}&set(data['ids'][held])
           or{row['pixel_sha256']for row in admissions}&set(data['pixel_sha256'][held])):raise ValueError('quality reservation admitted to a neural bank')
        (out/(arm+'_rgb_admissions.jsonl')).write_text(''.join(json.dumps(row,allow_nan=False)+'\n'for row in admissions))
    sets={arm:{row['sample_id']for row in values}for arm,values in selected.items()}
    report=dict(version='balanced-rf-gp-random-admissions-2',created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha256_file(Path(__file__)),parent_perception_identity=identity,pool_rows=len(rows),
        eligible_neural_rows=len(rows)-len(held),quality_reserved_rows=len(held),strata=192,per_stratum=16,
        training_bank_fraction=3072/(len(rows)-len(held)),review_benchmark_fraction=.1,
        bank_sha256={arm:sha256_file(out/(arm+'_rgb_admissions.jsonl'))for arm in selected},
        overlap={left+'__'+right:len(sets[left]&sets[right])for left,right in [('RF3072','GP3072'),('RF3072','Random3072'),('GP3072','Random3072')]},
        models={kind:sha256_file(model.root/'bundle_manifest.json')for kind,model in models.items()},
        quality_reservation_sha256=sha256_file(reservation),source_pack_sha256=sha256_file(path),
        source_index_sha256=sha256_file(s/'adaptation/registry/index_all.json'),
        selector_input_allowlist=['RGB/perception features','SDK weather/hour/road quotas','parent IDs/pixel hashes'],
        GT_read=False,beta=0.,information_fraction=0.,
        scope='Matched per-condition quota and same-parent score ranking. New training-bank fraction is distinct from the10% independent review benchmark.')
    save(out/'selection.json',report);(out/'_SUCCESS').write_text(sha256_file(out/'selection.json')+'\n')
    # Phase2: GT counts cannot change the now-frozen admissions. This pack is
    # for version-matched quality fitting, not an admission-time input.
    with np.load(a.old_quality_pack)as z:olddata={key:z[key]for key in z.files}
    with np.load(path)as z:newdata={key:z[key][held]for key in olddata}
    newdata['cohort']=np.full(len(held),'quality_fit')
    mixed={key:np.concatenate([olddata[key][oldtake],newdata[key]])for key in olddata}
    destination=s/'quality_fit2500_r2_mixed.npz';np.savez_compressed(destination,**mixed)
    save(destination.with_suffix('.json'),dict(sha256=sha256_file(destination),perception_identity=identity,
        checkpoint_sha256=identity['checkpoint_sha256'],perception_weights='model_state_dict',rows=2500,
        index_sha256=sha256_file(index),schema_sha256=sha256_file(s/'r2_packs/schema.json'),
        source_packs_sha256=[sha256_file(a.old_quality_pack),sha256_file(path)],source_sha256=sha256_file(Path(__file__))))
    save(s/'reports/quality_fit_mixed_ready.json',dict(status='complete',selection_sha256=sha256_file(out/'selection.json'),
        reservation_sha256=sha256_file(reservation),pack_sha256=sha256_file(destination),index_sha256=sha256_file(index),
        rows=2500,old_rows=1348,new_reserved_rows=1152,GT_join_after_selection_freeze=True))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()

"""Attach GT to already frozen matched banks; never modify their admissions."""
from pathlib import Path
import argparse
import json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.review_targets import support_aware_targets,review_target_definition_sha256


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();s=a.study
    if a.output.exists():raise ValueError('preserve an existing post-admission diagnostic')
    source=s/'bank_selection/selection.json';selection=read(source)
    if(s/'bank_selection/_SUCCESS').read_text().strip()!=sha256_file(source):raise ValueError('admissions were not frozen')
    pack=s/'r2_packs/adaptation.npz'
    if sha256_file(pack)!=selection['source_pack_sha256']:raise ValueError('candidate pack changed')
    reservation=s/'protocol/quality_fit_reservation_frozen.json'
    if sha256_file(reservation)!=selection['quality_reservation_sha256']:raise ValueError('quality reservation changed')
    banks={}
    # Check every admission fingerprint before reading the GT arrays.
    for arm,digest in selection['bank_sha256'].items():
        path=s/'bank_selection'/(arm+'_rgb_admissions.jsonl')
        if sha256_file(path)!=digest:raise ValueError('bank membership changed')
        banks[arm]=[json.loads(v)for v in path.read_text().splitlines()]
    with np.load(pack)as z:data={k:z[k]for k in ['ids','pixel_sha256','counts','site','weather','hour']}
    lookup={str(value):i for i,value in enumerate(data['ids'])}
    held=set(read(reservation)['reserved_ids']);eligible=np.asarray([str(v)not in held for v in data['ids']])
    if int(eligible.sum())!=selection['eligible_neural_rows']:raise ValueError('eligible population changed')
    target=support_aware_targets(data['counts']);utility=target['review_utility'];near=target['near']['error']
    roads=np.unique(data['site']);results={}
    def metrics(mask,denominator):
        error_count=int(near[denominator].sum());total=float(utility[denominator].sum());selected=int(mask.sum())
        return dict(selected_rows=selected,near_error_rows=int(near[mask].sum()),
            near_error_precision=float(near[mask].mean())if selected else None,
            near_error_recall=float(near[mask].sum()/error_count)if error_count else None,
            near_FN_rows=int(target['near']['false_negative'][mask].sum()),
            near_FP_rows=int(target['near']['false_positive'][mask].sum()),
            mean_supported_error_utility=float(utility[mask].mean())if selected else None,
            utility_recall=float(utility[mask].sum()/total)if total else None,
            selected_no_supported_error_fraction=float((utility[mask]==0).mean())if selected else None,
            mean_defined_whole_iou=float(np.nanmean(target['whole_frame_iou'][mask]))if np.isfinite(target['whole_frame_iou'][mask]).any()else None)
    for arm,admissions in banks.items():
        indices=np.array([lookup[row['sample_id']]for row in admissions],int)
        if len(np.unique(indices))!=3072 or not eligible[indices].all():raise ValueError('bank/reservation roles changed')
        if any(str(data['pixel_sha256'][i])!=row['pixel_sha256']for i,row in zip(indices,admissions)):raise ValueError('selected pixel identity changed')
        mask=np.zeros(len(eligible),bool);mask[indices]=True
        byroad={str(road):metrics(mask&(data['site']==road),eligible&(data['site']==road))for road in roads}
        conditions={}
        for weather,hour in sorted(set(zip(data['weather'],data['hour']))):
            condition=(data['weather']==weather)&(data['hour']==hour)
            conditions[str(int(weather))+'_'+str(int(hour))]=metrics(mask&condition,eligible&condition)
        results[arm]=dict(overall=metrics(mask,eligible),by_road=byroad,by_weather_hour=conditions)
    strata={}
    for i in np.flatnonzero(eligible):
        strata.setdefault((str(data['site'][i]),int(data['weather'][i]),int(data['hour'][i])),[]).append(int(i))
    if len(strata)!=192:raise ValueError('matched-bank strata changed')
    rng=np.random.default_rng(291129);random_reference=[];utility_oracle=[]
    for _ in range(100):
        indices=np.concatenate([rng.choice(strata[key],16,replace=False)for key in sorted(strata)])
        random_reference.append(dict(near_errors=int(target['near']['error'][indices].sum()),
            mean_utility=float(target['review_utility'][indices].mean())))
    for key in sorted(strata):
        indices=np.asarray(strata[key],int)
        utility_oracle.extend(indices[np.argsort(-target['review_utility'][indices],kind='stable')[:16]].tolist())
    bound=sum(min(16,int(target['near']['error'][indices].sum()))for indices in strata.values())
    pairs={};rng=np.random.default_rng(291129)
    for left,right in [('RF3072','Random3072'),('GP3072','Random3072'),('GP3072','RF3072')]:
        delta=np.array([results[left]['by_road'][str(road)]['mean_supported_error_utility']-
            results[right]['by_road'][str(road)]['mean_supported_error_utility']for road in roads])
        boot=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
        pairs[left+'__'+right]=dict(mean_road_delta=float(delta.mean()),road_deltas=delta.tolist(),
            conditional_road_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
    report=dict(version='post-admission-matched-bank-diagnostic-1',selection_sha256=sha256_file(source),
        source_pack_sha256=sha256_file(pack),source_sha256=sha256_file(Path(__file__)),
        target_definition_sha256=review_target_definition_sha256(),perception_identity=selection['parent_perception_identity'],
        pool_rows=len(eligible),eligible_rows=int(eligible.sum()),quality_reserved_rows=int((~eligible).sum()),
        training_bank_fraction=selection['training_bank_fraction'],results=results,paired_utility_differences=pairs,
        random100_quota_matched_reference={key:dict(mean=float(np.mean([v[key]for v in random_reference])),
            standard_deviation=float(np.std([v[key]for v in random_reference],ddof=1)),
            central95=np.quantile([v[key]for v in random_reference],[.025,.975]).tolist())for key in ['near_errors','mean_utility']},
        GT_only_oracle=dict(mean_supported_error_utility=float(target['review_utility'][utility_oracle].mean()),
            maximum_near_errors_under_condition_quotas=bound,uses_GT=True,never_admitted_to_training=True),
        banks_unchanged=True,retuning_performed=False,
        scope='Post-admission GT diagnostic of the future neural training pool, using nativePNG parent-r2 outputs. This is not the independent final confirmation, not a10% review-budget test and not evidence that retraining will improve. Four fixed roads and one random bank limit inference.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('POST-ADMISSION BANK DIAGNOSTIC',[(k,v['overall']['mean_supported_error_utility'])for k,v in results.items()],flush=True)


if __name__=='__main__':main()

"""Evaluate a frozen compact policy once on newly captured disjoint locations."""
from pathlib import Path
from datetime import datetime
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.compact_iou_policy import apply_iou_policy
from quality_estimation.compact_policy_assessment import assess
from quality_estimation.confirmation_geography import validate
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_target_registry import targets_for_pack,normal_mask
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.tolerant_review import tolerant_targets
from scripts.experiments.visibility_cycle_20261130.freeze_policy import verify
from scripts.experiments.compact_environment_20261201.compare_iou_policies import summary,metrics,window_selection

ROOT=Path(__file__).resolve().parents[3]
def read(p):return json.loads(Path(p).read_text())
def load(p):
    with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}


def paired_bootstrap(data,target,requests,repeats=1000):
    """Describe paired variation; four map locations do not establish coverage."""
    critical=target['error_targets'][:,[0,2]].astype(bool).any(1);normal=normal_mask(target)
    dark=np.isin(data['hour'],[1,3,5,17,19,23]);rng=np.random.default_rng(301211)
    roads=np.unique(data['site']);blocks={}
    for road in roads:
        groups={}
        for i in np.flatnonzero(data['site']==road):
            groups.setdefault((int(data['weather'][i]),int(data['hour'][i])),[]).append(i)
        blocks[str(road)]=[np.array(v)for v in groups.values()]
    values={'point_recall_gain_over_legacy':[],'dark_normal_reduction_over_common':[]}
    for _ in range(repeats):
        chunks=[]
        for road in rng.choice(roads,len(roads),replace=True):
            choices=blocks[str(road)]
            chunks.extend(choices[j]for j in rng.integers(0,len(choices),len(choices)))
        ix=np.concatenate(chunks);err=critical[ix];norm=(normal&dark)[ix]
        if err.any():values['point_recall_gain_over_legacy'].append(float(
            requests['primary'][ix][err].mean()-requests['legacy'][ix][err].mean()))
        if norm.any():values['dark_normal_reduction_over_common'].append(float(
            requests['same_GP_global'][ix][norm].mean()-requests['primary'][ix][norm].mean()))
    return dict(repeats=repeats,seed=301211,intervals={k:np.quantile(v,[.025,.5,.975]).tolist()if v else None for k,v in values.items()},
        scope='Descriptive paired road/condition resampling of frozen decisions; dependent frames and only four locations prevent a population coverage claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','pack','targets','registry','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve fresh confirmation outcomes; do not retune and overwrite')
    f=verify(a.freeze,ROOT);inputs=read(f['inputs']);schema_path=Path(inputs['schema']);schema=read(schema_path)
    receipt=read(a.pack.with_suffix('.json'));validate_pack_perception(receipt,f['perception_identity'],'model_state_dict')
    if (receipt['sha256']!=sha256_file(a.pack)or receipt['index_sha256']!=sha256_file(a.registry/'index.json')
            or receipt['schema_sha256']!=sha256_file(schema_path)):
        raise ValueError('fresh source pack, fixed schema or role index differs')
    registration=read(a.registry/'receipt.json')
    if registration['freeze_sha256']!=sha256_file(a.freeze)or not registration['primary_uniform_assessment']:
        raise ValueError('primary registration must follow this prospective freeze')
    d=load(a.pack);t=load(a.targets);tr=read(a.targets.with_suffix('.json'))
    if tr['sha256']!=sha256_file(a.targets)or tr['perception_identity']!=f['perception_identity']:
        raise ValueError('fresh GT/perception identity changed')
    for key in ['ids','counts','input_pixel_sha256','pixel_sha256']:
        if not np.array_equal(d[key],t[key]):raise ValueError('fresh GT/RGB arrays misaligned: '+key)
    rows=read(a.registry/'index.json')['confirmation']['rows']
    if d['ids'].tolist()!=[r['sample_id']for r in rows]or any(r['adaptation_role']!='confirmation'for r in rows):
        raise ValueError('confirmation membership/roles changed')
    for path in f['excluded_packs']:
        with np.load(path,allow_pickle=False)as z:
            for key in ['ids','pixel_sha256','input_pixel_sha256']:
                if set(d[key].tolist())&set(z[key].tolist()):raise ValueError('fresh confirmation overlaps an opened role: '+key)
    expected={}
    for path in f['plans']:
        for route in read(path)['routes']:
            if route['role']=='confirmation':
                expected.update({(route['route_id'],w,h):f['frames_per_condition']for w,h in route['conditions']})
    actual={}
    for row in rows:
        key=(row['site'],row['weather'],row['hour']);actual[key]=actual.get(key,0)+1
    if expected!=actual:raise ValueError('fresh condition grid differs from frozen plan')
    for path in f['excluded_packs']:
        with np.load(path,allow_pickle=False)as z:
            for key in ['ids','pixel_sha256','input_pixel_sha256']:
                if set(d[key].tolist())&set(z[key].tolist()):raise ValueError('fresh population overlaps opened '+key)
    geometry=validate(d['xy'],d['site'],f['geography_spec'])
    if not geometry['passed']:raise ValueError('captured geography failed: '+str(geometry['failed_checks']))
    a.output.mkdir(parents=True)
    target=targets_for_pack(t,f['primary_target']);models={};predictions={};scores={};requests={};results={}
    for name,entry in f['candidates'].items():
        model=models[name]=SupportAwareReview(entry['bundle'],perception_identity=f['perception_identity'])
        if name=='legacy':
            if (model.policy['mode']!='supported_utility'or model.policy['grouping']!='global'
                    or model.conditioning is not None or model.policy['beta']!=0):
                raise ValueError('legacy shortcut requires the exact global utility reference')
            q,cov=model.model.predict(feature_matrix(d,schema,model.quality_columns))
            error,ecov=model.errors.predict(feature_matrix(d,schema,model.error_columns),observation=False)
            pred=dict(estimated_iou=q[:,0].clip(0,1),quality_predictive_scale=np.sqrt(np.maximum(cov[:,0,0],1e-6)),
                raw_error_task_mean=error,utility_raw_mean=error@model.weights,review_score=error@model.weights)
        else:
            pred=model.predict(feature_matrix(d,schema,model.columns),feature_matrix(d,schema,model.environment.columns))
        recording=read(entry['recording_policy']);score=pred['review_score'];request=score>=recording['entry_score']
        predictions[name]=pred;scores[name]=score;requests[name]=request
        results[name]=summary(score,request,d,target)
        np.savez_compressed(a.output/(name+'_predictions.npz'),ids=d['ids'],**pred)
    primary,common=models['primary'],models['same_GP_global']
    for filename in ['quality_model.npz','error_model.npz','environment/environment_manifest.json']:
        if sha256_file(primary.root/filename)!=sha256_file(common.root/filename):
            raise ValueError('conditional/common comparison changed GP pair or appearance model')
    invariants=['guard_kind','guard_cutoff','near_guard_cutoff','offroad_guard_cutoff','head_guard_normal_tail_rate',
        'minimum_predicted_fraction','support_mode','minimum_predicted_near_pixels','minimum_visible_near_GT_support',
        'minimum_GT_support','quality_margin_scale','guard_margin_scale','quality_strict_comparison_margin','utility_weights',
        'require_GP_corroboration','moderate_near_cutoff','moderate_offroad_cutoff','moderate_guard_normal_tail_rate']
    if any(primary.iou_conditioning.get(k)!=common.iou_conditioning.get(k)for k in invariants):
        raise ValueError('conditional/common comparison changed guard, support or score units')
    if common.iou_conditioning['grouping']!='global'or common.iou_conditioning['groups']:
        raise ValueError('same-GP global comparator must have one constant reference')
    if not f['confirmation_gates'].get('require_conditional_advantage',True):
        gate=primary.iou_conditioning
        if (gate['kind']!='group_reference' or gate['grouping']!='global' or gate['groups']
                or gate['common_predicted_IoU_cutoff']!=common.iou_conditioning['common_predicted_IoU_cutoff']):
            raise ValueError('a common-only assessment cannot silently adopt a conditional reference')
    model=models['primary'];pred=predictions['primary']
    fraction=feature_matrix(d,schema,['global.lane_fraction'])[:,0]
    near_areas=np.array([np.count_nonzero(model.profile.small==model.profile.region_names.index(n))for n in ['near_left','near_right']],float)
    near=feature_matrix(d,schema,['near_left.lane_fraction','near_right.lane_fraction'])@near_areas
    env=model.environment.predict(feature_matrix(d,schema,model.environment.columns))
    for tau in [.5,.7]:
        gate=dict(model.iou_conditioning,kind='group_reference',grouping='global',groups={},common_predicted_IoU_cutoff=tau)
        applied=apply_iou_policy(pred['estimated_iou'],pred['utility_raw_mean'],fraction,env,gate,
            error_scores=pred['raw_error_task_mean'],predicted_near_pixels=near)
        name='fixed_'+str(tau)+'_same_support_guard';scores[name]=applied['review_rank_score'];requests[name]=applied['review_candidate']
        results[name]=summary(scores[name],requests[name],d,target)
        name='raw_'+str(tau)+'_no_guard';scores[name]=-pred['estimated_iou'];requests[name]=pred['estimated_iou']<tau
        results[name]=summary(scores[name],requests[name],d,target)
    # Simulator clock is evaluation metadata only. This diagnostic directly
    # checks a .5 night/.7 day proposal and cannot activate an online rule.
    clock_cut=np.where(np.isin(d['hour'],[1,3,5,17,19,23]),.5,.7)
    name='clock05night07day_offline_only'
    scores[name]=(clock_cut-pred['estimated_iou'])/.1
    requests[name]=pred['estimated_iou']<clock_cut
    results[name]=summary(scores[name],requests[name],d,target)
    sensitivity={}
    for recipe in ['coherent_contrast02_band32_r1','stats_r1','stats_r2']:
        alternative=tolerant_targets(t['stats_r2'])if recipe=='stats_r2'else targets_for_pack(t,recipe)
        sensitivity[recipe]={name:summary(scores[name],requests[name],d,alternative)for name in scores}
    valid=np.isfinite(d['y']);quality={}
    for name,pred in predictions.items():
        quality[name]=dict(rows=int(valid.sum()),MAE=float(np.abs(pred['estimated_iou'][valid]-d['y'][valid]).mean()),
            per_hour_MAE={str(h):float(np.abs(pred['estimated_iou'][valid&(d['hour']==h)]-d['y'][valid&(d['hour']==h)]).mean())for h in np.unique(d['hour'])})
    decision=assess(results['primary'],results['legacy'],results['same_GP_global'],results['fixed_0.7_same_support_guard'],
        f['confirmation_gates'],quality=dict(candidate_MAE=quality['primary']['MAE'],legacy_MAE=quality['legacy']['MAE']))
    groups={}
    for group in np.unique(env['environment_cluster']):
        where=env['environment_cluster']==group
        groups[str(group)]=dict(rows=int(where.sum()),OOD_rows=int((where&env['environment_ood']).sum()),
            estimated_IoU_quantiles=np.quantile(predictions['primary']['estimated_iou'][where],[.1,.5,.9]).tolist(),
            raw_IoU_quantiles=np.quantile(d['y'][where&valid],[.1,.5,.9]).tolist()if (where&valid).any()else None,
            applied_cutoff_quantiles=np.quantile(predictions['primary']['effective_predicted_IoU_cutoff'][where],[0,.5,1]).tolist(),
            hours={str(h):int((where&(d['hour']==h)).sum())for h in np.unique(d['hour'])})
    report=dict(version='compact-environment-fresh-assessment-1',freeze_sha256=sha256_file(a.freeze),
        frozen_utc=f['frozen_utc'],source_sha256=sha256_file(Path(__file__)),
        source_feature_pack_sha256=sha256_file(a.pack),target_pack_sha256=sha256_file(a.targets),
        rows=len(rows),conditions=len(actual),sites=len(np.unique(d['site'])),geometry=geometry,
        results=results,sensitivity=sensitivity,quality=quality,appearance_groups=groups,decision=decision,
        paired_bootstrap=paired_bootstrap(d,target,requests),
        evaluation_uses_GT=True,prediction_uses_GT=False,prediction_uses_simulator_clock_or_weather=False,
        current_online_pointer_changed=False,
        legacy_RGB_classifier_evaluated=False,
        legacy_scope='Exact global GP utility is evaluated directly; its diagnostic400-column weather/lighting tagger cannot change this policy.',
        scope='Fresh frozen same-map quality-location assessment, not NN-training geography independence or physical visibility truth. No tuning on this result.')
    (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'summary.json')+'\n')
    verify(a.freeze,ROOT)
    print('FRESH ASSESSMENT COMPLETE',decision,flush=True)


if __name__=='__main__':main()

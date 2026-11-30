"""Assess prospectively frozen policies on newly captured, held-out quality roads."""
from pathlib import Path
import argparse
import json
import math
import sys
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.scene_environment import PHOTO_COLUMNS
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.tolerant_review import tolerant_targets
from quality_estimation.offline_review_assessment import judge_offline,offline_conditional_benefit
from quality_estimation.experiment_scope import candidate_scope
from quality_estimation.review_target_registry import targets_for_pack,normal_mask
from quality_estimation.component_review import load_frozen_review

ROOT=Path(__file__).resolve().parents[3]
EPS=1e-12
sys.path.insert(0,str(ROOT))
from scripts.experiments.visibility_cycle_20261130.freeze_policy import verify
from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import review_metrics, score_summary


def read(path):return json.loads(Path(path).read_text())


def judge(candidate,legacy,random_recall,gates):
    """Predeclared recall/normal-request tradeoff; silence alone cannot pass."""
    p=candidate['pointwise'];b=candidate['fixed_budget']
    lp=legacy['pointwise'];lb=legacy['fixed_budget']
    failed=[]
    checks=[(b['overall']['critical_errors']>=gates['minimum_visible_critical_positives'],'critical_support'),
        (p['night']['review_normals']>=gates['minimum_night_review_normals'],'night_normal_support'),
        (p['day']['review_normals']>=gates['minimum_day_review_normals'],'day_normal_support'),
        (p['junction']['review_normals']>=gates['minimum_intersection_review_normals'],'junction_normal_support')]
    required=[b['overall']['critical_recall'],p['overall']['critical_recall'],
              p['night']['normal_false_request_rate'],p['day']['normal_false_request_rate'],
              p['junction']['normal_false_request_rate'],
              lb['overall']['critical_recall'],lp['overall']['critical_recall'],
              lp['night']['normal_false_request_rate'],lp['day']['normal_false_request_rate']]
    if any(v is None or not np.isfinite(v) for v in required):
        return dict(accepted=False,failed_gates=['undefined_required_metric'],acceptance_paths=[],
                    raw_near_FP_assessment='not reached')
    gain=b['overall']['critical_recall']-lb['overall']['critical_recall']
    checks.extend([
        (p['overall']['critical_recall']+EPS>=gates['minimum_pointwise_critical_recall'],'pointwise_critical_recall'),
        (gain+EPS>=-gates['maximum_fixed_budget_recall_drop_over_legacy'],'fixed_budget_noninferiority'),
        (b['overall']['critical_recall']+EPS>=gates['minimum_random_enrichment']*random_recall,'random_enrichment'),
        (p['night']['normal_false_request_rate']<=gates['maximum_night_normal_pointwise_false_request']+EPS,'night_normal_FPR'),
        (p['day']['normal_false_request_rate']<=gates['maximum_day_normal_pointwise_false_request']+EPS,'day_normal_FPR')])
    checks.append((p['junction']['normal_false_request_rate']<=gates['maximum_junction_normal_pointwise_false_request']+EPS,
                   'junction_normal_FPR'))
    assessed=[]
    for metric in ['raw_fixed_budget','raw_pointwise']:
        after=candidate[metric]['overall']['near_fp_recall'];before=legacy[metric]['overall']['near_fp_recall']
        if after is not None and before is not None:
            checks.append((after+EPS>=before-gates['maximum_raw_near_FP_recall_drop'],metric+'_near_FP_retention'))
            assessed.append(metric)
    failed.extend(name for passed,name in checks if not passed)
    paths=[];a=gates['acceptance_paths']['A_better_budget_retrieval']
    if gain+EPS>=a['minimum_fixed_budget_critical_recall_gain']:paths.append('A_better_budget_retrieval')
    c=gates['acceptance_paths']['B_fewer_normal_night_requests_with_noninferior_recall']
    if (lp['night']['normal_false_request_rate']-p['night']['normal_false_request_rate']+EPS>=c['minimum_night_normal_FPR_absolute_reduction']
        and p['overall']['critical_recall']+EPS>=lp['overall']['critical_recall']-c['maximum_pointwise_critical_recall_drop']
        and p['day']['normal_false_request_rate']<=lp['day']['normal_false_request_rate']+c['maximum_day_normal_FPR_absolute_increase']+EPS
        and p['overall']['selected']<=lp['overall']['selected']):
        paths.append('B_fewer_normal_night_requests_with_noninferior_recall')
    if not paths:failed.append('no_predeclared_improvement_path')
    j=gates['acceptance_paths'].get('C_fewer_junction_normal_requests_with_noninferior_recall')
    if j and(lp['junction']['normal_false_request_rate']-p['junction']['normal_false_request_rate']+EPS>=j['minimum_junction_normal_FPR_absolute_reduction']
        and p['overall']['critical_recall']+EPS>=lp['overall']['critical_recall']-j['maximum_pointwise_critical_recall_drop']
        and p['night']['normal_false_request_rate']<=lp['night']['normal_false_request_rate']+j['maximum_night_normal_FPR_absolute_increase']+EPS
        and p['day']['normal_false_request_rate']<=lp['day']['normal_false_request_rate']+j['maximum_day_normal_FPR_absolute_increase']+EPS
        and p['overall']['selected']<=lp['overall']['selected']):
        paths.append('C_fewer_junction_normal_requests_with_noninferior_recall')
        if 'no_predeclared_improvement_path'in failed:failed.remove('no_predeclared_improvement_path')
    return dict(accepted=not failed,failed_gates=failed,acceptance_paths=paths,
        fixed_budget_recall_gain=gain,raw_near_FP_assessment=assessed or'No raw near FP support; not established',
        random_enrichment=b['overall']['critical_recall']/random_recall if random_recall>0 else None)


def conditional_benefit(primary,global_control,criteria):
    b=primary['fixed_budget']['overall']['critical_recall']
    gb=global_control['fixed_budget']['overall']['critical_recall']
    p=primary['pointwise'];g=global_control['pointwise']
    if any(v is None for v in [b,gb,p['night']['normal_false_request_rate'],g['night']['normal_false_request_rate'],
                               p['overall']['critical_recall'],g['overall']['critical_recall']]):return False
    better_rank=b-gb+EPS>=criteria['minimum_budget_recall_gain']
    fewer_false=(g['night']['normal_false_request_rate']-p['night']['normal_false_request_rate']+EPS>=criteria['minimum_night_FPR_reduction']
        and p['overall']['critical_recall']+EPS>=g['overall']['critical_recall']-criteria['maximum_point_recall_drop']
        and b+EPS>=gb-criteria['maximum_budget_recall_drop'])
    return better_rank or fewer_false


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','pack','dense','environment','registry','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--components',type=Path,help='GT-free component inputs for an explicitly offline component candidate')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve independent assessments')
    freeze=verify(a.freeze,ROOT);receipt=read(a.pack.with_suffix('.json'))
    validate_pack_perception(receipt,freeze['perception_identity'],'model_state_dict')
    if receipt['sha256']!=sha256_file(a.pack)or receipt['index_sha256']!=sha256_file(a.registry/'index.json'):
        raise ValueError('confirmation pack changed')
    registration=read(a.registry/'receipt.json')
    if registration['freeze_sha256']!=sha256_file(a.freeze):raise ValueError('confirmation is not bound to this freeze')
    with np.load(a.pack)as z:data={k:z[k]for k in z.files}
    with np.load(a.dense)as z:dense={k:z[k]for k in z.files}
    with np.load(a.environment)as z:hist={k:z[k]for k in z.files}
    for field in ['ids','input_pixel_sha256']:
        if not np.array_equal(data[field],dense[field])or not np.array_equal(data[field],hist[field]):
            raise ValueError('fresh GT/RGB descriptors misaligned')
    dr=read(a.dense.with_suffix('.json'))
    if dr['sha256']!=sha256_file(a.dense)or dr['perception_identity']!=freeze['perception_identity']:
        raise ValueError('fresh dense target identity differs')
    if not np.array_equal(data['counts'],dense['counts']):raise ValueError('fresh raw counts differ')
    rows=read(a.registry/'index.json')['confirmation']['rows']
    if data['ids'].tolist()!=[r['sample_id']for r in rows]or any(r['adaptation_role']!='confirmation'for r in rows):
        raise ValueError('fresh membership or roles differ')
    expected={}
    for path in freeze['plans']:
        for route in read(path)['routes']:
            if route['role']=='confirmation':
                expected.update({(route['route_id'],w,h):freeze['frames_per_condition']for w,h in route['conditions']})
    actual={}
    for row in rows:
        key=(row['site'],row['weather'],row['hour']);actual[key]=actual.get(key,0)+1
    if expected!=actual:raise ValueError('fresh capture conditions do not match the frozen plan')
    for path in freeze['excluded_packs']:
        with np.load(path)as z:
            for key in ['ids','pixel_sha256','input_pixel_sha256']:
                if set(data[key].tolist())&set(z[key].tolist()):raise ValueError('confirmation overlaps an opened role: '+key)
    a.output.mkdir(parents=True)
    inputs=read(freeze['inputs']);schema=read(inputs['schema'])
    target=targets_for_pack(dense,freeze.get('primary_target','stats_r1'))
    if receipt['schema_sha256']!=sha256_file(Path(inputs['schema'])):
        raise ValueError('fresh feature-bank schema differs from the frozen inputs')
    raw=support_aware_targets(dense['counts']);results={};predictions={};quality=None
    component_data=None
    if any(e.get('kind')=='component_offline'for e in freeze['candidates'].values()):
        if a.components is None:raise ValueError('offline component candidate requires aligned component inputs')
        cr=read(a.components.with_suffix('.json'))
        if cr['sha256']!=sha256_file(a.components)or cr['perception_identity']!=freeze['perception_identity']:
            raise ValueError('fresh component bytes or NN identity differ')
        with np.load(a.components)as z:component_data={k:z[k]for k in ['X','areas','offsets','frame_ids','input_pixel_sha256','counts']}
        if (not np.array_equal(component_data['frame_ids'],data['ids'])or
                not np.array_equal(component_data['input_pixel_sha256'],data['input_pixel_sha256'])or
                not np.array_equal(component_data['counts'],data['counts'])):
            raise ValueError('fresh component membership, input pixels or raw counts differ')
    for name,entry in freeze['candidates'].items():
        model=load_frozen_review(entry,scope=candidate_scope(freeze),perception_identity=freeze['perception_identity'])
        if hist['columns'].tolist()!=model.environment.hist_columns:raise ValueError('fresh histogram feature order differs')
        environment=np.c_[hist['X'],data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
        extra={'components':component_data}if entry.get('kind')=='component_offline'else{}
        pred=model.predict(feature_matrix(data,schema,model.columns),environment,**extra)
        if quality is not None and not np.array_equal(pred['estimated_iou'],quality):raise ValueError('whole-IoU GP changed between policies')
        quality=pred['estimated_iou'];policy=read(entry['recording_policy']);score=pred['review_score']/policy['entry_score']
        results[name]=dict(score_summary(score,score>=1,data,target,raw),
            eligible_context_reference_rate=float(pred.get('contextual_reference_used',np.zeros(len(rows))).mean()))
        predictions[name]=pred
        np.savez_compressed(a.output/(name+'_predictions.npz'),ids=data['ids'],normalized_review_score=score,**pred)
    results['uniform_predicted_IoU_07_control']=score_summary(-quality,quality<.7,data,target,raw)
    rng=np.random.default_rng(301130);random_recalls=[]
    for repeat in range(100):
        mask=np.zeros(len(rows),bool)
        for start in range(0,len(rows),100):
            stop=min(start+100,len(rows));mask[rng.choice(np.arange(start,stop),math.ceil((stop-start)*.1),replace=False)]=True
        random_recalls.append(review_metrics(mask,data,target)['overall']['critical_recall'])
    random_mean=float(np.mean(random_recalls));gates=freeze['confirmation_gates']
    decisions={name:judge(value,results['legacy'],random_mean,gates)for name,value in results.items()
               if name not in ['legacy','uniform_predicted_IoU_07_control']}
    selected=None;conditional_gain=None
    if 'same_GP_global'in results:
        conditional_gain=conditional_benefit(results['primary'],results['same_GP_global'],freeze['conditional_benefit_criteria'])
    if decisions['primary']['accepted']and(conditional_gain is None or conditional_gain):selected='primary'
    elif 'same_GP_global'in decisions and decisions['same_GP_global']['accepted']:selected='same_GP_global'
    scope=candidate_scope(freeze)
    if scope!='online_if_validated':selected=None
    offline_decisions={};offline_selected=None;offline_gain=None
    if freeze.get('offline_gates'):
        offline_decisions={name:judge_offline(value,results['legacy'],random_mean,freeze['offline_gates'])
            for name,value in results.items()if name not in ['legacy','uniform_predicted_IoU_07_control']}
        if 'same_GP_global'in results:
            offline_gain=offline_conditional_benefit(results['primary'],results['same_GP_global'],
                freeze['offline_conditional_benefit_criteria'])
        if offline_decisions['primary']['accepted']and(offline_gain is None or offline_gain):
            offline_selected='primary'
        elif 'same_GP_global'in offline_decisions and offline_decisions['same_GP_global']['accepted']:
            offline_selected='same_GP_global'
    if scope=='diagnostic_only':offline_selected=None
    normal=normal_mask(target)
    descriptive={};quality_metrics={}
    base_prediction=predictions['legacy']
    where_groups=[('overall',np.ones(len(rows),bool)),
                  ('night',np.isin(data['hour'],[0,1,2,3,4,5,19,20,21,22,23])),
                  ('day',(data['hour']>=8)&(data['hour']<=17)),
                  ('junction',np.char.find(data['site'].astype(str),'junction')>=0)]
    for name,where in where_groups:
        valid=where&np.isfinite(raw['whole_frame_iou'])
        truth=raw['whole_frame_iou'][valid]
        quality_metrics[name]=dict(defined_rows=int(valid.sum()),
            MAE=float(np.abs(truth-quality[valid]).mean())if valid.any()else None,
            empirical_interval90_coverage=float(((truth>=base_prediction['interval90_lower'][valid])&
                (truth<=base_prediction['interval90_upper'][valid])).mean())if valid.any()else None)
    for name,where in [('night',np.isin(data['hour'],[0,1,2,3,4,5,19,20,21,22,23])),
                       ('day',(data['hour']>=8)&(data['hour']<=17)),
                       ('junction',np.char.find(data['site'].astype(str),'junction')>=0)]:
        take=normal&where&np.isfinite(raw['whole_frame_iou'])
        descriptive[name]=dict(defined_review_normals=int(take.sum()),
            raw_IoU_below07=int((take&(raw['whole_frame_iou']<.7)).sum()),
            fraction_raw_IoU_below07=float((raw['whole_frame_iou'][take]<.7).mean())if take.any()else None)
    report=dict(version='frozen-visibility-policy-assessment-1',results=results,decisions=decisions,
        perception_identity=freeze['perception_identity'],
        candidate_bundle_manifests={name:entry['bundle_manifest_sha256']for name,entry in freeze['candidates'].items()},
        selected_candidate=selected,online_candidate_accepted=selected is not None,
        candidate_use=scope,
        offline_decisions=offline_decisions,selected_offline_candidate=offline_selected,
        offline_conditional_benefit_over_same_GP_global=offline_gain,
        conditional_benefit_over_same_GP_global=conditional_gain,
        random=dict(repeats=100,critical_recall_mean=random_mean,
            central95_randomization_range=np.quantile(random_recalls,[.025,.975]).tolist(),population_confidence_interval=False),
        low_IoU_does_not_equal_critical_review=descriptive,
        unchanged_whole_IoU_GP_diagnostics=quality_metrics,
        rows=len(rows),conditions=len(actual),roads=len(np.unique(data['site'])),
        raw_near_FP_frames=int(raw['near']['false_positive'].sum()),
        raw_near_FN_frames=int(raw['near']['false_negative'].sum()),
        source_freeze_sha256=sha256_file(a.freeze),source_registration_sha256=sha256_file(a.registry/'receipt.json'),
        source_pack_sha256=sha256_file(a.pack),source_dense_sha256=sha256_file(a.dense),
        source_environment_sha256=sha256_file(a.environment),source_sha256=sha256_file(Path(__file__)),
        source_components_sha256=sha256_file(a.components)if a.components else None,
        model_or_threshold_changed_after_freeze=False,
        primary_target_recipe=freeze.get('primary_target','stats_r1'),
        pointwise_rates_are_not_live_clip_rates=True,physical_visibility_GT_available=False,
        scope=freeze['scope'])
    (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    verify(a.freeze,ROOT)
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'summary.json')+'\n')
    print(json.dumps(dict(rows=len(rows),selected_candidate=selected,decisions=decisions),indent=2),flush=True)


if __name__=='__main__':main()

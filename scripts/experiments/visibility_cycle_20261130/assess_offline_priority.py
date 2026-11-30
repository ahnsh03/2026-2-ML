"""Evaluate a new prospective offline priority; never modifies live recording."""
from pathlib import Path
import argparse,json,math,sys
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.scene_environment import PHOTO_COLUMNS
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.review_target_registry import targets_for_pack,normal_mask
from quality_estimation.offline_priority import judge_balanced,macro_recall
ROOT=Path(__file__).resolve().parents[3]
EPS=1e-12
sys.path.insert(0,str(ROOT))
from scripts.experiments.visibility_cycle_20261130.freeze_offline_priority import verify as verify_priority,load as load_priority
from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import review_metrics,score_summary

def read(path):return json.loads(Path(path).read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','pack','dense','environment','registry','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--components',type=Path,help='GT-free component inputs for an explicitly offline component candidate')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve independent assessments')
    freeze=verify_priority(a.freeze,ROOT);receipt=read(a.pack.with_suffix('.json'))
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
    if any(e.get('kind')=='offline_priority'for e in freeze['candidates'].values()):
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
        model=load_priority(entry,ROOT)
        if hist['columns'].tolist()!=model.environment.hist_columns:raise ValueError('fresh histogram feature order differs')
        environment=np.c_[hist['X'],data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
        extra={'components':component_data}if entry.get('kind')=='offline_priority'else{}
        pred=model.predict(feature_matrix(data,schema,model.columns),environment,**extra)
        if quality is not None and not np.array_equal(pred['estimated_iou'],quality):raise ValueError('whole-IoU GP changed between policies')
        quality=pred['estimated_iou']
        score=pred['ranking_score']if entry['kind']=='offline_priority'else pred['review_score']/freeze['legacy_entry_score']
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
    random_mean=float(np.mean(random_recalls))
    decisions={name:judge_balanced(results[name],results['legacy'],target,freeze['balanced_gates'])
               for name in ['primary','same_GP_global']}
    pa=results['primary']['fixed_budget'];ga=results['same_GP_global']['fixed_budget']
    pm,gm=macro_recall(pa['overall']),macro_recall(ga['overall']);criteria=freeze['conditional_criteria']
    defined=all(v is not None for v in [pm,gm,ga['night']['normal_false_request_rate'],pa['night']['normal_false_request_rate'],pa['overall']['critical_recall'],ga['overall']['critical_recall']])
    conditional_gain=defined and(pm-gm+EPS>=criteria['minimum_macro_gain']or(
        ga['night']['normal_false_request_rate']-pa['night']['normal_false_request_rate']+EPS>=criteria['minimum_night_normal_reduction']
        and pm+EPS>=gm-criteria['maximum_macro_drop']
        and pa['overall']['critical_recall']+EPS>=ga['overall']['critical_recall']-criteria['maximum_union_drop']))
    selected=None
    if decisions['primary']['accepted']and conditional_gain:selected='primary'
    elif decisions['same_GP_global']['accepted']:selected='same_GP_global'
    scope='offline_only'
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
    report=dict(version='frozen-offline-priority-assessment-1',results=results,decisions=decisions,
        perception_identity=freeze['perception_identity'],
        candidate_bundle_manifests={name:entry['bundle_manifest_sha256']for name,entry in freeze['candidates'].items()},
        selected_candidate=None,online_candidate_accepted=False,
        candidate_use=scope,
        offline_decisions=decisions,selected_offline_candidate=selected,
        offline_conditional_benefit_over_same_GP_global=bool(conditional_gain),
        conditional_benefit_over_same_GP_global=bool(conditional_gain),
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
        pointwise_rates_are_not_live_clip_rates=True,pointwise_priority_is_not_a_recording_threshold=True,physical_visibility_GT_available=False,
        scope=freeze['scope'])
    (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    verify_priority(a.freeze,ROOT)
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'summary.json')+'\n')
    print(json.dumps(dict(rows=len(rows),selected_offline_candidate=selected,online_candidate_accepted=False,decisions=decisions),indent=2),flush=True)


if __name__=='__main__':main()

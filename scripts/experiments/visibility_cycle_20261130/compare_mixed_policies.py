"""Compare frozen-X review targets and RGB-conditioned gates on new Dev roads.

This is a development comparison. It never opens confirmation, publishes a
release, or interprets a GP score as an observed failure probability.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, balanced_accuracy_score
from common.bridge import sha256_file
from quality_estimation.conditioned_review import fit_conditioned_gate, conditioned_review_score
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.scene_environment import PHOTO_COLUMNS, SceneEnvironment
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import validate_model_perception, validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.support_review_selection import select_supported_review
from quality_estimation.tolerant_review import tolerant_targets
from quality_estimation.review_target_registry import targets_for_pack,normal_mask


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def select_windows(ids, score, *, seed=301130):
    selected = np.zeros(len(ids), bool)
    for start in range(0, len(ids), 100):
        stop = min(start + 100, len(ids))
        take, _, _ = select_supported_review(ids[start:stop], score[start:stop],
            np.zeros(stop-start), np.zeros(stop-start, int), math.ceil((stop-start)*.1),
            beta=0, balanced_floor=0, audit_fraction=.1, information_fraction=0,
            information_mode='pointwise', seed=seed)
        selected[start + take] = True
    return selected


def review_metrics(mask, data, target):
    critical = target['error_targets'][:, [0, 2]].astype(bool).any(1)
    eligible=np.asarray(target.get('normal_eligible',np.ones(len(mask),bool)),bool)
    fn, fp = target['near']['false_negative'], target['near']['false_positive']
    def subset(where):
        normal = ~critical & eligible & where
        unknown = ~critical & ~eligible & where
        error = critical & where
        selected = mask & where
        def frac(a, b):
            return float(a.sum()/b.sum()) if b.any() else None
        return dict(rows=int(where.sum()), selected=int(selected.sum()),
            critical_errors=int(error.sum()), review_normals=int(normal.sum()),
            review_unknowns=int(unknown.sum()),selected_unknowns=int((selected&unknown).sum()),
            unknown_request_rate=frac(selected&unknown,unknown),
            critical_recall=frac(mask & error, error), critical_precision=frac(selected & critical, selected),
            normal_false_request_rate=frac(mask & normal, normal),
            near_fn_recall=frac(selected & fn, where & fn), near_fp_recall=frac(selected & fp, where & fp))
    hours=data['hour']
    return dict(overall=subset(np.ones(len(mask), bool)),
        night=subset(np.isin(hours, [0,1,2,3,4,5,19,20,21,22,23])),
        day=subset((hours>=8)&(hours<=17)),
        twilight=subset(np.isin(hours, [6,7,18])),
        junction=subset(np.char.find(data['site'].astype(str),'junction')>=0),
        absent_GT=subset(target['whole_gt_pixels']<50),
        by_hour={str(h):subset(hours==h) for h in np.unique(hours)},
        by_road={str(r):subset(data['site']==r) for r in np.unique(data['site'])})


def score_summary(score, point, data, target, raw):
    fixed=select_windows(data['ids'],score)
    return dict(fixed_budget=review_metrics(fixed,data,target),
        pointwise=review_metrics(point,data,target),
        raw_fixed_budget=review_metrics(fixed,data,raw),
        raw_pointwise=review_metrics(point,data,raw))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve Dev comparisons')
    spec=json.loads(a.inputs.read_text())
    if set(spec['datasets'])!={'calibration','development','old_development','opened_confirmation'}:
        raise ValueError('explicit new Dev/Cal and opened regression roles required')
    model=SupportAwareReview(spec['reference_bundle'])
    recording=json.loads(Path(spec['reference_recording_policy']).read_text())
    if recording['bundle_manifest_sha256']!=sha256_file(model.root/'bundle_manifest.json'):
        raise ValueError('reference recording gate belongs to a different bundle')
    schema=json.loads(Path(spec['schema']).read_text())
    data={};targets={};raw={};hist={};quality={}
    for role,entry in spec['datasets'].items():
        pack=Path(entry['pack']);receipt=json.loads(pack.with_suffix('.json').read_text())
        validate_pack_perception(receipt,model.identity,'model_state_dict')
        if role=='calibration'and receipt.get('role')!='calibration_only':
            raise ValueError('thresholds require an explicitly separate calibration population')
        if receipt['sha256']!=sha256_file(pack):raise ValueError('feature pack changed')
        data[role]=load(pack);dense_path=Path(entry['dense']);dense=load(dense_path)
        dense_receipt=json.loads(dense_path.with_suffix('.json').read_text())
        if dense_receipt['sha256']!=sha256_file(dense_path)or dense_receipt['perception_identity']!=model.identity:
            raise ValueError('dense identity or bytes differ')
        for key in ['ids','input_pixel_sha256','counts']:
            if not np.array_equal(dense[key],data[role][key]):raise ValueError('dense targets misaligned')
        targets[role]=targets_for_pack(dense,spec.get('target_recipe','stats_r1'));raw[role]=support_aware_targets(dense['counts'])
        hist[role]=load(entry['environment'])
        for key in ['ids','input_pixel_sha256']:
            if not np.array_equal(hist[role][key],data[role][key]):raise ValueError('RGB environment misaligned')
        quality[role]=np.clip(model.model.predict(feature_matrix(data[role],schema,model.quality_columns))[0][:,0],0,1)
    if len(np.unique(data['calibration']['site']))<2:raise ValueError('separate calibration road segments required')
    a.output.mkdir(parents=True);(a.output/'predictions').mkdir()
    environment={};environment_records={}
    for entry in spec['contexts']:
        name=entry['name'];root=Path(entry['bundle']);env=SceneEnvironment(root)
        environment[name]={}
        for role in data:
            if hist[role]['columns'].tolist()!=env.hist_columns:raise ValueError('RGB histogram columns differ')
            vector=np.c_[hist[role]['X'],data[role]['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
            pred=env.predict(vector);environment[name][role]=pred
            np.savez_compressed(a.output/'predictions'/('environment_'+name+'_'+role+'.npz'),ids=data[role]['ids'],**pred)
        audit={}
        for role,pred in environment[name].items():
            hour=data[role]['hour']
            light=np.where(np.isin(hour,[0,1,2,3,4,5,19,20,21,22,23]),2,
                np.where(np.isin(hour,[6,7,18]),1,0))
            audit[role]=dict(ood_rate=float(pred['environment_ood'].mean()),
                cluster_weather_AMI=float(adjusted_mutual_info_score(data[role]['weather'],pred['environment_cluster'])),
                cluster_lighting_AMI=float(adjusted_mutual_info_score(light,pred['environment_cluster'])),
                frozen_RGB_weather_balanced_accuracy=float(balanced_accuracy_score(data[role]['weather'],pred['predicted_weather'])),
                frozen_RGB_lighting_balanced_accuracy=float(balanced_accuracy_score(light,pred['predicted_lighting'])),
                cluster_counts={str(c):int((pred['environment_cluster']==c).sum())for c in np.unique(pred['environment_cluster'])})
        environment_records[name]=dict(bundle=str(root),manifest_sha256=sha256_file(root/'environment_manifest.json'),
            representation=env.spec['representation'],audit=audit,
            simulator_labels_used_only_for_offline_audit=True)
    predictions={};model_records={}
    entries=[dict(name='legacy_GP_control',model=None)]+spec['error_models']
    for entry in entries:
        name=entry['name'];path=Path(entry['model'])if entry['model']else model.root/model.error_files[0]
        gp=SpatialQualityGP.load(path);validate_model_perception(gp,model.spec)
        columns=gp.feature_names_.tolist()
        if not columns or len(set(columns))!=len(columns):raise ValueError('invalid error GP columns')
        predictions[name]={}
        for role in data:
            error,cov=gp.predict(feature_matrix(data[role],schema,columns),observation=False)
            predictions[name][role]=error
            np.savez_compressed(a.output/'predictions'/('GP_'+name+'_'+role+'.npz'),
                ids=data[role]['ids'],error=error,latent_covariance=cov,estimated_iou=quality[role])
        metadata=json.loads(path.with_suffix('.json').read_text())if entry['model']else None
        model_records[name]=dict(model=str(path),model_sha256=sha256_file(path),target_record=metadata,
                                feature_columns=columns)
        print('GP PREDICTIONS COMPLETE',name,flush=True)
    results={};policies={};summary_rows=[]
    for role in data:
        if role=='calibration':continue
        error=predictions['legacy_GP_control'][role]
        score=error@model.weights/recording['entry_score']
        results[role]={'legacy_op2':score_summary(score,score>=1,data[role],targets[role],raw[role]),
            'uniform_predicted_IoU_07_control':score_summary(-quality[role],quality[role]<.7,data[role],targets[role],raw[role])}
    normal=normal_mask(targets['calibration'])
    for model_name in predictions:
        for env_name in environment:
            ce=environment[env_name]['calibration'];cc=predictions[model_name]['calibration']
            for far_weight in spec.get('far_weights',[0.,.25]):
                weights=np.array([1.,far_weight,.5]);cal_score=cc@weights
                for grouping in spec.get('groupings',['global','cluster','appearance','cluster_appearance']):
                    for guard in [False,True]:
                        name='__'.join([model_name,env_name,'far'+str(far_weight),grouping,'guard'if guard else'plain'])
                        gate=fit_conditioned_gate(cal_score,cc[:,0],normal,ce,data['calibration']['site'],
                            grouping=grouping,maximum_normal_rate=.05,near_override=guard)
                        gate.update(utility_weights=weights.tolist())
                        policies[name]=dict(error_model=model_name,environment=env_name,gate=gate,
                            publishable=True,existing_error_GP_reused=model_name=='legacy_GP_control')
                        for role in results:
                            error=predictions[model_name][role]
                            applied=conditioned_review_score(error@weights,error[:,0],environment[env_name][role],gate)
                            score=applied['normalized_review_score']
                            results[role][name]=dict(score_summary(score,score>=1,data[role],targets[role],raw[role]),
                                eligible_context_reference_rate=float(applied['used_group_reference'].mean()))
                        r=results['development'][name]
                        summary_rows.append(dict(name=name,model=model_name,environment=env_name,
                            grouping=grouping,near_guard=guard,far_weight=far_weight,
                            budget_recall=r['fixed_budget']['overall']['critical_recall'],
                            point_recall=r['pointwise']['overall']['critical_recall'],
                            night_FPR=r['pointwise']['night']['normal_false_request_rate'],
                            day_FPR=r['pointwise']['day']['normal_false_request_rate'],
                            junction_FPR=r['pointwise']['junction']['normal_false_request_rate'],
                            point_selected=r['pointwise']['overall']['selected']))
    rng=np.random.default_rng(301130);random={}
    for role in results:
        recall=[]
        for repeat in range(100):
            mask=np.zeros(len(data[role]['ids']),bool)
            for start in range(0,len(mask),100):
                stop=min(start+100,len(mask));mask[rng.choice(np.arange(start,stop),math.ceil((stop-start)*.1),replace=False)]=True
            recall.append(review_metrics(mask,data[role],targets[role])['overall']['critical_recall'])
        random[role]=dict(repeats=100,critical_recall_mean=float(np.mean(recall)),
            central95_randomization_range=np.quantile(recall,[.025,.975]).tolist(),
            population_confidence_interval=False)
    out=dict(version='mixed-Dev-context-policy-comparison-1',results=results,summary_rows=summary_rows,
        random=random,models=model_records,contexts=environment_records,
        primary_target='Explicit recipe near FN/FP or offroad FP; unknown FN support excluded from normal reference; far-only weakness separate',
        primary_target_recipe=spec.get('target_recipe','stats_r1'),
        raw_near_outcomes_also_reported=True,online_GT_or_simulator_tags_used=False,
        uses_calibration_GT=True,normal_definition_is_not_a_safety_claim=True,
        inputs_sha256=sha256_file(a.inputs),source_sha256=sha256_file(Path(__file__)),confirmation_accessed=False)
    (a.output/'policies.json').write_text(json.dumps(policies,indent=2,allow_nan=False)+'\n')
    out['policies_sha256']=sha256_file(a.output/'policies.json')
    (a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('COMPLETE',len(policies),'Dev policies, no confirmation access',flush=True)


if __name__=='__main__':main()

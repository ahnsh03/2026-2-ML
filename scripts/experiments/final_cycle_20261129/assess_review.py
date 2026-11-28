"""Assess frozen online-window review rules, attaching GT only after selection."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,math,sys
import numpy as np
from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.evidence_metrics import quality_summary
try:from .select_review import metrics,environment_vectors
except ImportError:from select_review import metrics,environment_vectors
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scene_cycle_20261128'))
from assess_confirmation import review_gate,support_summary
from assess_environment_context import classification
from sklearn.metrics import adjusted_mutual_info_score,roc_auc_score


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def environment_summary(model,pred,data,target):
    hour=data['hour'];lighting=np.where((hour>=8)&(hour<18),0,np.where(((hour>=6)&(hour<8))|((hour>=18)&(hour<20)),1,2))
    truth=dict(weather=data['weather'].astype(int),lighting=lighting,
               presence=(target['scene_gt_class']==2).astype(int),appearance=pred['appearance_bin'])
    direct=dict(weather=pred['predicted_weather'],lighting=pred['predicted_lighting'],presence=(pred['expected_near_marking_score']>.5).astype(int))
    classes=dict(weather=6,lighting=3,presence=2,appearance=3);groups=pred['environment_cluster']
    return dict(classifier={key:classification(truth[key],value,classes[key])for key,value in direct.items()},
        cluster_semantic={key:classification(value,np.asarray(model.environment.spec['semantic_mapping'][key],int)[groups],classes[key])for key,value in truth.items()},
        cluster_ami={key:float(adjusted_mutual_info_score(value,groups))for key,value in truth.items()},
        cluster_counts=np.bincount(groups,minlength=model.environment.spec['k']).tolist(),
        ood_fraction=float(pred['environment_ood'].mean()),method=model.environment.spec['method'],
        representation=model.environment.representation,k=model.environment.spec['k'],
        scope='Fixed fit-derived RGB classifiers/cluster maps; SDK weather/hour are evaluation labels only. Appearance is measured brightness, not clock truth.')


def uncertainty_summary(pred,target,kind):
    if kind!='GP':return dict(available=False)
    near=target['near'];far=target['far']
    retained=(near['gt_pixels']>=50)&(near['predicted_pixels']>=50)&~near['error']
    groups=dict(near_or_offroad_error=near['error']|target['offroad']['false_positive'],
                retained_near_far_error=retained&far['error'],no_supported_error=target['review_utility']==0)
    sd=np.asarray(pred['utility_latent_sd'],float)
    return dict(available=True,groups={key:dict(rows=int(mask.sum()),mean_sd=float(sd[mask].mean())if mask.any()else None,
        median_sd=float(np.median(sd[mask]))if mask.any()else None)for key,mask in groups.items()},
        near_error_auc=float(roc_auc_score(near['error'],sd))if len(np.unique(near['error']))==2 else None,
        scope='Post-freeze diagnostic of latent utility SD. No new threshold, feature, probability calibration or selector is fitted on confirmation.')


def apply_prior_runtime_guards(results,rules):
    reference=results[rules['reference_name']]
    for name,result in results.items():
        if name==rules['reference_name']:continue
        quality=result['quality_gate'];review=result['review_gate']
        if (result['supported_quality_macro_mae']>reference['supported_quality_macro_mae']
                +rules['maximum_supported_quality_macro_mae_increase']+1e-12):
            quality['failed_gates'].append('previous_runtime_quality_retention')
        for metric,limit,reason in [
                ('utility_road_macro','maximum_utility_road_macro_recall_loss','previous_runtime_utility_retention'),
                ('near_error_road_macro','maximum_near_road_macro_recall_loss','previous_runtime_near_retention')]:
            before=reference['review'][metric];after=result['review'][metric]
            if before is not None and (after is None or after<before-rules[limit]-1e-12):
                review['failed_gates'].append(reason)
        quality['passes']=not quality['failed_gates'];review['passes']=not review['failed_gates']
        result['previous_runtime_comparison']=dict(
            reference_name=rules['reference_name'],
            supported_quality_macro_mae_delta=result['supported_quality_macro_mae']-reference['supported_quality_macro_mae'],
            scope=rules['scope'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['freeze','source-index','environment-features','schema','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();freeze=read(a.freeze);schema=read(a.schema)
    if a.output.exists():raise ValueError('preserve confirmation evidence')
    cohort=a.source_index.parent.parent;complete=read(cohort/'COLLECTION_COMPLETE.json')
    if complete['plan_sha256']!=freeze['confirmation_plan_sha256']:raise ValueError('confirmation plan changed')
    before=list(cohort.glob('*_before.json'))
    if not before or any(datetime.fromisoformat(read(v)['utc'])<datetime.fromisoformat(freeze['frozen_utc'])for v in before):
        raise ValueError('confirmation collection predates model freeze')
    source=read(a.source_index)['confirmation']['rows'];ids=[r['sample_id']for r in source]
    pixels=[r['pixel_sha256']for r in source]
    a.output.mkdir(parents=True);prepared={};windows=[np.arange(i,min(len(ids),i+freeze['window']))for i in range(0,len(ids),freeze['window'])]
    # Phase1: RGB/perception arrays only. Every model's selections are frozen
    # before a single GT count array is read by this assessment.
    for candidate in freeze['review_candidates']:
        name=candidate['name'];path=Path(candidate['pack']);bundle=Path(candidate['bundle'])
        if sha256_file(bundle/'bundle_manifest.json')!=candidate['bundle_manifest_sha256']:raise ValueError('frozen bundle changed')
        receipt=read(path.with_suffix('.json'));validate_pack_perception(receipt,candidate['perception_identity'],'model_state_dict')
        if(receipt['sha256']!=sha256_file(path)or receipt['index_sha256']!=sha256_file(a.source_index)
           or receipt['schema_sha256']!=sha256_file(path.parent/'schema.json')):raise ValueError('confirmation pack provenance changed')
        with np.load(path)as z:data={k:z[k]for k in ['ids','pixel_sha256','rgb','output','relations','uncertainty','morphology','site','hour','weather','xy','cohort']}
        with np.load(path)as z:
            if 'input_pixel_sha256'in z.files:data['input_pixel_sha256']=z['input_pixel_sha256'].copy()
        if data['ids'].tolist()!=ids or data['pixel_sha256'].tolist()!=pixels or not np.all(data['cohort']=='confirmation'):
            raise ValueError('confirmation membership differs')
        model=SupportAwareReview(bundle,perception_identity=candidate['perception_identity'])
        evaluation_encoding=receipt.get('rgb_input_transform',{'kind':'native'})
        training_encoding=model.spec.get('training_rgb_input_transform',{'kind':'native'})
        if evaluation_encoding!=training_encoding:
            rules=freeze.get('prior_runtime_retention',{})
            if (not candidate.get('diagnostic_only')or not candidate.get('operational_encoding_shift')
                    or name!=rules.get('reference_name')
                    or candidate['bundle_manifest_sha256']!=rules.get('reference_bundle_manifest_sha256')
                    or evaluation_encoding!=rules.get('reference_evaluation_transform')
                    or training_encoding!={'kind':'native'}):
                raise ValueError('frozen review camera encoding differs')
        x=feature_matrix(data,schema,model.columns);env=environment_vectors(data,a.environment_features,schema,model.environment)
        pred=model.predict(x,env);selected=[];details=[]
        for w in windows:
            pp={key:value[w]for key,value in pred.items()}
            take,_,detail=model.select_with_features(data['ids'][w],pp,math.ceil(len(w)*freeze['fraction']),x[w],seed=freeze['seed_per_window'])
            selected.extend(w[take].tolist());details.append(detail)
        selected=np.asarray(selected,int)
        save(a.output/(name+'_RGB_selection.json'),dict(selected_ids=data['ids'][selected].tolist(),
            budget=len(selected),windows=len(windows),source_pack_sha256=sha256_file(path),
            bundle_manifest_sha256=candidate['bundle_manifest_sha256'],uses_GT=False,
            selected_utc=datetime.now(timezone.utc).isoformat(),details=details))
        np.savez_compressed(a.output/(name+'_predictions.npz'),ids=data['ids'],**pred)
        prepared[name]=(candidate,model,data,pred,selected)
    selections={name:sha256_file(a.output/(name+'_RGB_selection.json'))for name in prepared}
    prediction_hashes={name:sha256_file(a.output/(name+'_predictions.npz'))for name in prepared}
    save(a.output/'all_RGB_selections_frozen.json',dict(selection_sha256=selections,
        prediction_sha256=prediction_hashes,GT_read=False,created_utc=datetime.now(timezone.utc).isoformat()))
    # Phase2: fixed offline GT assessment. Random/GT-oracle diagnostics below
    # cannot change the already written admissions, models or policies.
    results={};reference_gt=None
    for name,(candidate,model,data,pred,selected)in prepared.items():
        with np.load(candidate['pack'])as z:counts=z['counts'].copy()
        gt=counts[:,:,0]+counts[:,:,2]
        if reference_gt is not None and not np.array_equal(reference_gt,gt):raise ValueError('cross-version GT support differs')
        reference_gt=gt;target=support_aware_targets(counts);data['counts']=counts
        value=metrics(selected,data,target)
        positives=int(target['near']['error'].sum())
        window_bound=sum(min(int(target['near']['error'][w].sum()),math.ceil(len(w)*freeze['fraction']))for w in windows)
        value['near_review'].update(window_only_event_upper_bound=window_bound,
            window_only_recall_upper_bound=window_bound/positives if positives else None,
            fraction_of_window_upper_bound=value['near_review']['selected_events']/window_bound if window_bound else None,
            ceiling_scope='Window-only oracle bound; ignores fixed random-audit and environment-floor constraints. The ordinary budget ceiling is an unconstrained count bound.')
        value.update(near_error_positives=int(target['near']['error'].sum()),
            near_error_positive_roads=sum(bool(target['near']['error'][data['site']==road].any())for road in np.unique(data['site'])))
        rng=np.random.default_rng(291129);random=[]
        for _ in range(freeze['gates']['review']['random_trials']):
            chosen=np.concatenate([rng.choice(w,math.ceil(len(w)*freeze['fraction']),replace=False)for w in windows])
            random.append(metrics(chosen,data,target))
        keys=['utility_road_macro','utility_recall','near_error_road_macro','near_fn_recall','near_fp_recall','selected_no_supported_error_fraction']
        random_mean={key:float(np.mean([v[key]for v in random if v[key]is not None]))if any(v[key]is not None for v in random)else None for key in keys}
        oracle=np.concatenate([w[np.argsort(-target['review_utility'][w],kind='stable')[:math.ceil(len(w)*freeze['fraction'])]]for w in windows])
        quality=target['whole_frame_iou'];valid=np.isfinite(quality);supported=valid&(target['whole_gt_pixels']>=50)
        covered=(quality>=pred['interval90_lower'])&(quality<=pred['interval90_upper'])
        byroad={str(road):dict(rows=int(((data['site']==road)&supported).sum()),
            mae=float(np.abs(quality[(data['site']==road)&supported]-pred['estimated_iou'][(data['site']==road)&supported]).mean()),
            interval90_coverage=float(covered[(data['site']==road)&supported].mean()),
            mean_interval90_width=float((pred['interval90_upper']-pred['interval90_lower'])[(data['site']==road)&supported].mean()))
            for road in np.unique(data['site'])if ((data['site']==road)&supported).any()}
        if not byroad:raise ValueError('no supported quality population')
        mask=np.zeros(len(ids),bool);mask[selected]=True
        results[name]=dict(perception_identity=model.identity,quality_kind=model.kind,error_kind=model.error_kind,
            quality_columns=len(model.quality_columns),error_columns=len(model.error_columns),
            source_training_quality_columns=model.spec['quality_model_record'].get('source_training_feature_count',len(model.quality_columns)),
            source_training_error_columns=model.spec['error_model_record'].get('source_training_feature_count',len(model.error_columns)),
            quality=quality_summary(quality,pred['estimated_iou'],data['site']),supported_quality_by_road=byroad,
            supported_quality_macro_mae=float(np.mean([v['mae']for v in byroad.values()])),
            supported_interval90_macro_coverage=float(np.mean([v['interval90_coverage']for v in byroad.values()])),
            supported_interval90_macro_mean_width=float(np.mean([v['mean_interval90_width']for v in byroad.values()])),
            interval90_coverage=float(covered[valid].mean())if valid.any()else None,
            interval90_mean_width=float(np.mean(pred['interval90_upper']-pred['interval90_lower'])),
            review=value,random100_mean=random_mean,oracle_windowed=metrics(oracle,data,target),
            review_gate=review_gate(value,random_mean,freeze['gates']['review']),
            support_by_hour={str(int(h)):support_summary(selected,target,data['hour']==h)for h in np.unique(data['hour'])},
            support_by_segment={str(road):support_summary(selected,target,data['site']==road)for road in np.unique(data['site'])},
            support_by_weather_hour={str(int(w))+'_'+str(int(h)):support_summary(selected,target,(data['weather']==w)&(data['hour']==h))for w,h in sorted(set(zip(data['weather'],data['hour'])))},
            environment=environment_summary(model,pred,data,target),uncertainty=uncertainty_summary(pred,target,model.error_kind),
            policy=model.policy,selected_ids=data['ids'][selected].tolist(),source_pack_sha256=sha256_file(candidate['pack']),
            source_bundle_sha256=candidate['bundle_manifest_sha256'],selection_sha256=selections[name],
            predictions_sha256=prediction_hashes[name])
        model.verify_unchanged()
        print('FROZEN REVIEW',name,results[name]['supported_quality_macro_mae'],value['utility_recall'],results[name]['review_gate'],flush=True)
    parent=results[freeze['parent_review_name']];gate=freeze['gates']['quality']
    for result in results.values():
        failed=[]
        if result['supported_quality_macro_mae']>parent['supported_quality_macro_mae']+gate['maximum_macro_mae_increase_vs_parent_pipeline']+1e-12:failed.append('quality_mae_retention')
        if result['supported_interval90_macro_coverage']<gate['minimum_interval90_macro_coverage']-1e-12:failed.append('interval90_coverage')
        result['quality_gate']=dict(passes=not failed,failed_gates=failed)
    if freeze.get('prior_runtime_retention'):
        apply_prior_runtime_guards(results,freeze['prior_runtime_retention'])
    document=dict(version='final-cycle-windowed-confirmation-1',results=results,
        confirmation_freeze_sha256=sha256_file(a.freeze),source_index_sha256=sha256_file(a.source_index),
        environment_features_sha256=sha256_file(a.environment_features),source_sha256=sha256_file(Path(__file__)),
        window=freeze['window'],budget_fraction=freeze['fraction'],selection_before_GT=True,
        no_post_confirmation_retuning=True,automatic_adoption_performed=False,
        scope='Frozen weather/hour sweep on new same-map links. Whole-frame IoU and fixed offline image-band events; no physical visibility/safety labels. Temporal windows are this benchmark order, not independent natural traffic samples.')
    save(a.output/'summary.json',document);(a.output/'_SUCCESS').write_text(sha256_file(a.output/'summary.json')+'\n')


if __name__=='__main__':main()

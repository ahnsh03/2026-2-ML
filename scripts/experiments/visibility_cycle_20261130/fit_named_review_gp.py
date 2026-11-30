"""Fit a named review target with explicit unknown-support row exclusion.

An independently named eligibility recipe permits a matched full-GT control
on exactly the same eligible images. No Cal/Dev target selects hyperparameters.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score,mean_absolute_error
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_feature_recipe import resolve_review_features
from quality_estimation.review_target_registry import targets_for_pack,target_definition
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception,validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.visibility_targets import visibility_definition_sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference-bundle','fit-pack','fit-index','target-pack','schema','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--target-recipe',required=True)
    p.add_argument('--eligibility-recipe')
    p.add_argument('--feature-recipe',type=Path)
    p.add_argument('--task-view',choices=['union','FN'],default='union')
    p.add_argument('--kernel-modes',nargs='+',choices=['additive','isotropic','additive_product'],default=['additive'])
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve named-target GP experiments')
    root=Path(__file__).resolve().parents[3]
    implementation={str(path.relative_to(root)):sha256_file(path)for path in [
        Path(__file__),*[root/'src/quality_estimation'/name for name in [
            'coherent_visibility.py','review_target_registry.py','tolerant_review.py',
            'spatial_gp.py','region_feature_views.py','review_feature_recipe.py','fit_population.py','component_review.py']]]}
    def verify_implementation():
        if any(sha256_file(root/name)!=digest for name,digest in implementation.items()):
            raise ValueError('named-target GP implementation changed while fitting')
    reference=SupportAwareReview(a.reference_bundle)
    receipt=json.loads(a.fit_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,reference.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.fit_pack):raise ValueError('feature pack changed')
    with np.load(a.fit_pack)as z:data={k:z[k]for k in z.files}
    role_sha=require_fitting_population(data['ids'].tolist(),a.fit_index,receipt)
    tr=json.loads(a.target_pack.with_suffix('.json').read_text())
    if tr['sha256']!=sha256_file(a.target_pack)or tr['perception_identity']!=reference.identity:
        raise ValueError('target bytes or perception differ')
    with np.load(a.target_pack)as z:dense={k:z[k]for k in z.files}
    for key in ['ids','input_pixel_sha256','counts']:
        if not np.array_equal(data[key],dense[key]):raise ValueError('target membership or pixels differ')
    target=targets_for_pack(dense,a.target_recipe)
    eligibility_recipe=a.eligibility_recipe or a.target_recipe
    eligibility=targets_for_pack(dense,eligibility_recipe)
    if a.task_view=='FN':
        if a.target_recipe!='coherent_contrast02_band16_r1'or eligibility_recipe!=a.target_recipe:
            raise ValueError('FN component submodel requires coherent16 support eligibility')
        from quality_estimation.component_review import FN_targets,FN_definition
        target=FN_targets(dense);eligibility=target
    take=eligibility.get('training_eligible',np.ones(len(data['ids']),bool))
    schema=json.loads(a.schema.read_text());columns,groups=resolve_review_features(reference,schema,a.feature_recipe)
    x=feature_matrix(data,schema,columns)[take];road=data['group'][take]
    if len(x)<30 or len(np.unique(road))<3:raise ValueError('eligible fitting support insufficient')
    folds=list(GroupKFold(3).split(x,groups=road))
    critical=target['error_targets'][take][:,[0,2]].astype(bool).any(1)
    if len(np.unique(critical))<2:raise ValueError('both eligible review classes required')
    a.output.mkdir(parents=True)
    np.savez_compressed(a.output/'fitting_membership.npz',ids=data['ids'],eligible=take,
                        eligible_ids=data['ids'][take],excluded_ids=data['ids'][~take])
    records=[]
    for mode in ['binary_events','continuous_severity']:
        y=target['error_targets'if mode=='binary_events'else'severity'][take]
        ranked=[]
        for kernel,length,noise in [(kernel,length,noise)for kernel in a.kernel_modes for length,noise in [(1.4,.1),(2.8,.03)]]:
            began=time.monotonic();params=dict(feature_groups=groups,task_correlation=0.,
                kernel_mode=kernel,length_multiplier=length,noise_variance=noise)
            oof=np.full_like(y,np.nan)
            for train,valid in folds:
                assert not set(road[train])&set(road[valid])
                model=SpatialQualityGP(**params).fit(x[train],y[train])
                oof[valid]=model.predict_mean(x[valid])
            ap=float(average_precision_score(critical,oof[:,0]+.5*oof[:,2]))
            mae=float(mean_absolute_error(y[:,[0,2]],np.clip(oof[:,[0,2]],0,1)))
            record=dict(target_mode=mode,parameters=params,critical_average_precision=ap,
                        near_offroad_MAE=mae,seconds=time.monotonic()-began)
            ranked.append((record,oof));print('NAMED CV',mode,length,noise,ap,mae,flush=True)
        ranked.sort(key=lambda item:(-item[0]['critical_average_precision'],
            item[0]['near_offroad_MAE']if a.task_view=='union'else 0.))
        winner,oof=ranked[0]
        candidate_records=[dict(r)for r,_ in ranked]
        model=SpatialQualityGP(**winner['parameters']).fit(x,y)
        definition=FN_definition(mode)if a.task_view=='FN'else target_definition(a.target_recipe,mode)
        model.feature_names_=np.array(columns);model.target_names_=np.array(definition['error_target_names'])
        model.profile_version_=np.array(schema['profile']);model.regions_sha256_=np.array(schema['regions_sha256'])
        verify_implementation()
        bind_model_perception(model,reference.identity,'model_state_dict');path=a.output/(mode+'_rank1.npz');model.save(path)
        np.savez_compressed(a.output/(mode+'_oof.npz'),ids=data['ids'][take],error=oof,critical=critical)
        winner.update(definition=definition,target_definition_sha256=visibility_definition_sha256(definition),
            columns=columns,target_recipe=a.target_recipe,eligibility_recipe=eligibility_recipe,task_view=a.task_view,
            fitting_pool_rows=len(data['ids']),fitted_rows=len(x),excluded_unknown_rows=int((~take).sum()),
            fitting_membership_sha256=sha256_file(a.output/'fitting_membership.npz'),
            all_CV_candidates=candidate_records,
            fitting_pack_sha256=sha256_file(a.fit_pack),role_index_sha256=role_sha,
            target_pack_sha256=sha256_file(a.target_pack),model_sha256=sha256_file(path),
            perception_identity=reference.identity,whole_IoU_target_changed=False,
            Dev_or_Cal_used=False,current_Dev_or_Cal_used=False,
            former_development_reopened=bool(receipt.get('former_Dev_reopened',False)),
            fitting_role_transition_protocol_sha256=receipt.get('transition_protocol_sha256'),
            implementation_sha256=implementation,source_sha256=sha256_file(Path(__file__)))
        path.with_suffix('.json').write_text(json.dumps(winner,indent=2,allow_nan=False)+'\n')
        records.append(dict(model=path.name,sha256=sha256_file(path),fitted_rows=len(x),target_mode=mode))
    verify_implementation()
    (a.output/'complete.json').write_text(json.dumps(dict(records=records,
        fitting_pool_rows=len(data['ids']),eligible_rows=int(take.sum()),
        excluded_unknown_rows=int((~take).sum()),confirmation_accessed=False),indent=2)+'\n')


if __name__=='__main__':main()

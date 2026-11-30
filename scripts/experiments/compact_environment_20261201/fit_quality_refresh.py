"""Choose a same-column quality GP refresh using fitting-role folds only."""
from pathlib import Path
import argparse,json,time
import numpy as np
from sklearn.model_selection import GroupKFold
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception,validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference-bundle','fit-pack','fit-index','schema','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve fitting-only quality refreshes')
    reference=SupportAwareReview(a.reference_bundle)
    receipt=json.loads(a.fit_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,reference.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.fit_pack):raise ValueError('fitting pack changed')
    if receipt['schema_sha256']!=sha256_file(a.schema):raise ValueError('fitting schema changed')
    with np.load(a.fit_pack,allow_pickle=False)as z:data={k:z[k]for k in z.files}
    role_sha=require_fitting_population(data['ids'].tolist(),a.fit_index,receipt)
    columns=reference.quality_columns;schema=json.loads(a.schema.read_text())
    keep=np.isfinite(data['y']);x=feature_matrix(data,schema,columns)[keep]
    y=data['y'][keep,None];road=data['group'][keep]
    if len(x)<30 or len(np.unique(road))<3:raise ValueError('separate fitting groups required')
    folds=list(GroupKFold(3).split(x,groups=road));records=[]
    for mode in ['isotropic','additive']:
        for length,noise in [(2.8,.03),(1.4,.1)]:
            started=time.monotonic();params=dict(length_multiplier=length,noise_variance=noise,
                task_correlation=0.,feature_groups=reference.model.feature_groups,kernel_mode=mode)
            oof=np.empty_like(y,dtype=float)
            for fit,valid in folds:
                assert not set(road[fit])&set(road[valid])
                gp=SpatialQualityGP(**params).fit(x[fit],y[fit]);oof[valid]=gp.predict_mean(x[valid])
            mae=float(np.abs(oof[:,0].clip(0,1)-y[:,0]).mean())
            records.append((dict(parameters=params,CV_MAE=mae,seconds=time.monotonic()-started),oof))
            print('QUALITY CV',mode,length,noise,mae,flush=True)
    records.sort(key=lambda r:r[0]['CV_MAE']);winner,oof=records[0]
    a.output.mkdir(parents=True)
    gp=SpatialQualityGP(**winner['parameters']).fit(x,y)
    gp.feature_names_=np.array(columns);gp.target_names_=np.array(['whole_frame_lane_iou'])
    gp.profile_version_=np.array(schema['profile']);gp.regions_sha256_=np.array(schema['regions_sha256'])
    bind_model_perception(gp,reference.identity,'model_state_dict');path=a.output/'quality_model.npz';gp.save(path)
    if not np.array_equal(gp.predict_mean(x[:32]),SpatialQualityGP.load(path).predict_mean(x[:32])):
        raise ValueError('portable quality GP changed on reload')
    np.savez_compressed(a.output/'CV_predictions.npz',ids=data['ids'][keep],predicted=oof[:,0],y=y[:,0],
                        excluded_undefined_ids=data['ids'][~keep])
    report=dict(winner=winner,candidates=[r for r,_ in records],fitted_rows=len(x),
        columns=columns,perception_identity=reference.identity,fitting_pack_sha256=sha256_file(a.fit_pack),
        fitting_role_index_sha256=role_sha,source_sha256=sha256_file(Path(__file__)),
        model_sha256=sha256_file(path),Cal_or_Dev_used=False,NN_weights_changed=False,
        CV_scope='Source group IDs held out; cross-study physical geography can overlap inside fitting. Fresh disjoint confirmation is required for a generalization claim.')
    path.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('QUALITY REFRESH COMPLETE',len(x),winner['CV_MAE'],flush=True)


if __name__=='__main__':main()

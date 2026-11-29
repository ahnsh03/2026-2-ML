"""Fit bounded GP review targets with explicit small image-grid tolerance."""
from pathlib import Path
import argparse
import json
import time
import sys
import numpy as np
import scipy
from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception, validate_pack_perception
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.tolerant_review import tolerant_targets, tolerant_review_definition
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.review_feature_recipe import resolve_review_features, review_implementation_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['reference-bundle','fit-pack','fit-index','target-pack','schema','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--radius',type=int,default=1)
    p.add_argument('--feature-recipe',type=Path)
    p.add_argument('--length-multiplier',type=float)
    p.add_argument('--noise-variance',type=float)
    p.add_argument('--task-correlation',type=float)
    p.add_argument('--kernel-mode',choices=['isotropic','additive','product','additive_product'])
    p.add_argument('--target-modes',nargs='+',default=['binary_events','continuous_severity'])
    a=p.parse_args()
    implementation=review_implementation_snapshot()
    if a.output.exists():raise ValueError('preserve tolerant-GP fits')
    a.output.mkdir(parents=True)
    model=SupportAwareReview(a.reference_bundle);schema=json.loads(a.schema.read_text())
    receipt=json.loads(a.fit_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.fit_pack):raise ValueError('fitting pack changed')
    with np.load(a.fit_pack)as z:data={k:z[k]for k in z.files}
    role_sha=require_fitting_population(data['ids'].tolist(),a.fit_index,receipt)
    target_receipt=json.loads(a.target_pack.with_suffix('.json').read_text())
    if target_receipt['sha256']!=sha256_file(a.target_pack)or target_receipt['perception_identity']!=model.identity:raise ValueError('target identity/bytes differ')
    with np.load(a.target_pack)as z:
        for key in ['ids','input_pixel_sha256']:
            if not np.array_equal(z[key],data[key]):raise ValueError('target/input pixels or membership differ')
        target=tolerant_targets(z['stats_r'+str(a.radius)])
    columns,groups=resolve_review_features(model,schema,a.feature_recipe)
    x=feature_matrix(data,schema,columns)
    params={key:getattr(model.errors,key)for key in ['length_multiplier','noise_variance','task_correlation','feature_groups','kernel_mode','kernel_group_weights']}
    params.update(feature_groups=groups,kernel_group_weights=None)
    for key in ['length_multiplier','noise_variance','task_correlation','kernel_mode']:
        if getattr(a,key) is not None:params[key]=getattr(a,key)
    records=[]
    for mode in a.target_modes:
        began=time.monotonic();definition=tolerant_review_definition(a.radius,mode)
        y=target['error_targets']if mode=='binary_events'else target['severity']
        gp=SpatialQualityGP(**params).fit(x,y);gp.feature_names_=np.array(columns);gp.target_names_=np.array(definition['error_target_names'])
        if implementation!=review_implementation_snapshot():raise ValueError('GP/target implementation changed during fitting')
        gp.profile_version_=np.array(schema['profile']);gp.regions_sha256_=np.array(schema['regions_sha256']);bind_model_perception(gp,model.identity,'model_state_dict')
        out=a.output/(mode+'.npz');gp.save(out)
        if not np.array_equal(gp.predict(x[:32])[0],SpatialQualityGP.load(out).predict(x[:32])[0]):raise ValueError('saved GP differs')
        record=dict(target_mode=mode,definition=definition,target_definition_sha256=visibility_definition_sha256(definition),
            fitted_rows=len(x),positive_events=target['error_targets'].sum(0).astype(int).tolist(),target_means=y.mean(0).tolist(),
            columns=columns,parameters=params,perception_identity=model.identity,
            feature_recipe_sha256=sha256_file(a.feature_recipe)if a.feature_recipe else None,
            implementation_sha256=implementation,
            execution_environment=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),
            fitting_pack_sha256=sha256_file(a.fit_pack),role_index_sha256=role_sha,target_pack_sha256=sha256_file(a.target_pack),
            model_sha256=sha256_file(out),source_sha256=sha256_file(Path(__file__)),seconds=time.monotonic()-began,
            whole_IoU_target_changed=False,RGB_copies=0)
        out.with_suffix('.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');records.append(record);print('MODEL COMPLETE',mode,record['seconds'],flush=True)
    (a.output/'complete.json').write_text(json.dumps(dict(records=records),indent=2)+'\n')


if __name__=='__main__':main()

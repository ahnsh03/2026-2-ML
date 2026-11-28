"""Dev-only per-column diagnostics; never alter a selected or frozen model."""
from pathlib import Path
import argparse
import json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.support_aware_review import SupportAwareReview


def gp_mean(model, x):
    # The exact mean expression from SpatialQualityGP.predict, omitting the
    # variance matrix multiplication for hundreds of mean-only permutations.
    x=np.asarray(x,np.float64)
    if x.ndim!=2 or x.shape[1]!=model.n_features_in_ or not np.isfinite(x).all():
        raise ValueError('invalid GP diagnostic input')
    z=(x[:,model.selected_]-model.x_mean_)/model.x_scale_*model.x_weight_
    mean=(model.kernel(z,model.X_)@model.weights_)*model.task_eigenvalues_[None,:]
    return (mean@model.task_eigenvectors_.T)*model.y_scale_+model.y_mean_


def balanced_brier(prediction, targets, weights):
    prediction=np.clip(np.asarray(prediction,float),0,1)
    loss=[]
    for j in range(targets.shape[1]):
        loss.append(np.mean([np.mean((prediction[targets[:,j]==v,j]-v)**2)
            for v in [0,1]if np.any(targets[:,j]==v)]))
    return float(np.dot(loss,weights))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ready',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve an existing feature audit')
    read=lambda path:json.loads(Path(path).read_text())
    ready=read(a.ready);schema=read(ready['schema']);path=Path(ready['development_pack'])
    receipt=read(path.with_suffix('.json'))
    if sha256_file(path)!=receipt['sha256']or receipt['perception_identity']!=ready['perception_identity']:
        raise ValueError('Dev input identity changed')
    with np.load(path)as z:data={key:z[key]for key in z.files}
    target=support_aware_targets(data['counts']);quality=target['whole_frame_iou']
    supported=np.isfinite(quality)&(target['whole_gt_pixels']>=50)
    if not supported.any():raise ValueError('no supported quality targets')
    model=SupportAwareReview(Path(ready['bundles']['primary']),perception_identity=ready['perception_identity'])
    output={};parity={}
    for task,columns,kind,objects in [('quality',model.quality_columns,model.kind,model.model),
            ('supported_error',model.error_columns,model.error_kind,model.errors)]:
        x=feature_matrix(data,schema,columns)
        if kind=='GP':
            direct=objects.predict(x)[0];fast=gp_mean(objects,x)
            parity[task]=float(np.max(abs(direct-fast)))
            if parity[task]>1e-12:raise ValueError('mean-only diagnostic differs from the actual fitted model')
            predict=lambda xx:gp_mean(objects,xx)
        elif task=='quality':predict=lambda xx:objects.predict(xx)[:,None]
        else:predict=lambda xx:np.column_stack([forest.predict(xx)for forest in objects])
        def loss(pred):
            if task=='supported_error':return balanced_brier(pred,target['error_targets'],model.weights)
            residual=abs(np.clip(pred[:,0],0,1)-quality)
            return float(np.mean([residual[supported&(data['site']==road)].mean()
                for road in np.unique(data['site'][supported])]))
        baseline=loss(predict(x));records=[]
        for j,column in enumerate(columns):
            changes=[]
            for repeat in range(3):
                shuffled=x.copy();shuffled[:,j]=np.random.default_rng(291129+repeat).permutation(shuffled[:,j])
                changes.append(loss(predict(shuffled))-baseline)
            record=dict(column=column,mean_delta=float(np.mean(changes)),repeats=changes)
            record['delta_dev_mae'if task=='quality'else'balanced_brier_delta']=record['mean_delta']
            records.append(record)
        output[task]=dict(kind=kind,baseline=baseline,columns=records,permutation=records,
            scope='Dev diagnostic conditional on correlated features. A small or negative permutation score alone does not establish that a column can be deleted.')
    a.output.mkdir(parents=True)
    for task,value in output.items():(a.output/(task+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    for task,key in [('quality','quality_model_record'),('supported_error','error_model_record')]:
        (a.output/(task+'_record.json')).write_text(json.dumps(model.spec[key],indent=2,allow_nan=False)+'\n')
    summary=dict(version='selected-column-dev-audit-1',ready_sha256=sha256_file(a.ready),
        development_pack_sha256=sha256_file(path),bundle_manifest_sha256=sha256_file(model.root/'bundle_manifest.json'),
        perception_identity=model.identity,columns={k:len(v['columns'])for k,v in output.items()},
        mean_only_max_differences=parity,confirmation_accessed=False,automatic_feature_deletion=False,
        source_sha256=sha256_file(Path(__file__)))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('SELECTED COLUMN DEV AUDIT',summary['columns'],flush=True)


if __name__=='__main__':main()

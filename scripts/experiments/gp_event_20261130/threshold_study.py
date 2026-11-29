"""Compare IoU triage and supported-error GP policies at an identical budget."""
from pathlib import Path
import argparse,json,math
import numpy as np
from sklearn.isotonic import IsotonicRegression
from common.bridge import sha256_file
from quality_estimation.calibrate_recording import conservative_upper_cutoff
from quality_estimation.environment_selection import calibrated_priority
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.support_review_selection import select_supported_review


def load(path):
    with np.load(path)as z:return {k:z[k]for k in z.files}


def select(ids,score):
    chosen=[]
    for start in range(0,len(ids),100):
        w=np.arange(start,min(len(ids),start+100))
        take,_,_=select_supported_review(ids[w],score[w],np.zeros(len(w)),np.zeros(len(w),int),
            math.ceil(len(w)*.1),beta=0,balanced_floor=0,audit_fraction=.1,information_fraction=0,
            information_mode='pointwise',seed=281128)
        chosen.extend(w[take].tolist())
    return np.array(chosen,int)


def metrics(chosen,targets):
    near=targets['near']['error'];utility=targets['review_utility'];errors=targets['error_targets'].any(1)
    return dict(selected=len(chosen),near_errors=int(near[chosen].sum()),near_errors_total=int(near.sum()),
        near_error_recall=float(near[chosen].sum()/near.sum()),
        weighted_error_recall=float(utility[chosen].sum()/utility.sum()),
        selected_with_supported_error_fraction=float(errors[chosen].mean()),
        near_fn_recall=float(targets['near']['false_negative'][chosen].sum()/targets['near']['false_negative'].sum()),
        near_fp_recall=float(targets['near']['false_positive'][chosen].sum()/targets['near']['false_positive'].sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','dev-pack','cal-pack','schema','dev-predictions','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve threshold comparisons')
    model=SupportAwareReview(a.bundle);data=load(a.dev_pack);cal=load(a.cal_pack);pred=load(a.dev_predictions)
    schema=json.loads(a.schema.read_text())
    if data['ids'].tolist()!=pred['ids'].tolist():raise ValueError('prediction IDs differ')
    x=feature_matrix(data,schema,model.error_columns);cx=feature_matrix(cal,schema,model.error_columns)
    error,_=model.errors.predict(x,observation=False);ce,_=model.errors.predict(cx,observation=False)
    targets=support_aware_targets(data['counts']);ct=support_aware_targets(cal['counts'])
    raw=error@model.weights
    if not np.allclose(raw,pred['review_score'],atol=1e-8,rtol=0):raise ValueError('GP review scores differ')
    scores=dict(GP_raw_mean=raw,GP_bounded_mean=np.clip(error,0,1)@model.weights)
    cal_scores=dict(GP_raw_mean=ce@model.weights,GP_bounded_mean=np.clip(ce,0,1)@model.weights)
    transformed=[];cal_transformed=[];knots=[]
    for i in range(3):
        fit=IsotonicRegression(out_of_bounds='clip').fit(ce[:,i],ct['error_targets'][:,i])
        transformed.append(fit.predict(error[:,i]));cal_transformed.append(fit.predict(ce[:,i]))
        knots.append(dict(x=fit.X_thresholds_.tolist(),y=fit.y_thresholds_.tolist()))
    scores['GP_isotonic_mean']=np.column_stack(transformed)@model.weights
    cal_scores['GP_isotonic_mean']=np.column_stack(cal_transformed)@model.weights
    # Any single constant threshold gives the same mean-shortfall ranking.
    for threshold in [.4,.5,.6,.7,.8]:scores['mean_shortfall_'+str(threshold)]=threshold-pred['estimated_iou']
    for threshold in [.5,.7,.8]:
        scores['calibrated_low_iou_'+str(threshold)]=calibrated_priority(pred['estimated_iou'],model.residuals,
            scale=pred['quality_predictive_scale'],threshold=threshold)
    references={str(w):float(np.quantile(ct['whole_frame_iou'][(cal['weather']==w)&(ct['whole_gt_pixels']>=50)],.2))
        for w in np.unique(cal['weather'])if np.sum((cal['weather']==w)&(ct['whole_gt_pixels']>=50))>=30}
    inferred=np.array([references.get(str(v),.7)for v in pred['predicted_weather']])
    actual=np.array([references.get(str(v),.7)for v in data['weather']])
    scores['inferred_weather_relative_shortfall']=inferred-pred['estimated_iou']
    scores['SDK_weather_relative_shortfall_oracle']=actual-pred['estimated_iou']
    results={name:metrics(select(data['ids'],score),targets)for name,score in scores.items()}
    normal=~ct['error_targets'].any(1)
    event_gates={}
    for name,score in cal_scores.items():
        event_gates[name]={}
        for maximum_rate in [.01,.05,.1]:
            threshold=conservative_upper_cutoff(score[normal],maximum_rate)
            triggered=scores[name]>=threshold
            event_gates[name][str(maximum_rate)]=dict(entry_score=threshold,
                development_frame_trigger_rate=float(triggered.mean()),
                development_trigger_supported_error_precision=float(targets['error_targets'][triggered].any(1).mean())if triggered.any()else None,
                development_near_error_recall=float(targets['near']['error'][triggered].sum()/targets['near']['error'].sum()),
                scope='Pointwise score threshold; not consecutive/cooldown clip rate.')
    oracle=[]
    for start in range(0,len(raw),100):
        w=np.arange(start,min(len(raw),start+100));oracle.extend(w[np.argsort(-targets['review_utility'][w],kind='stable')[:math.ceil(len(w)*.1)]])
    report=dict(version='GP-threshold-development-1',role='latest opened development, not independent test',
        rows=len(raw),budget_fraction=.1,window=100,audit_fraction=.1,results=results,
        unconstrained_within_window_utility_oracle=metrics(np.array(oracle),targets),
        weather_IoU_reference_lower_quintiles=references,recording_score_gate_tradeoff=event_gates,
        isotonic_knots=knots,perception_identity=model.identity,
        bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        dev_pack_sha256=sha256_file(a.dev_pack),cal_pack_sha256=sha256_file(a.cal_pack),
        source_sha256=sha256_file(Path(__file__)),
        caveats=['Weather-relative IoU references are triage baselines, not visibility or safety truth.',
                 'Isotonic calibration is fitted on Cal and chosen on Dev; its in-Cal event gate is a research diagnostic, not calibrated coverage.',
                 'The deployed 0.7 is not the supported-error recording threshold.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(results,allow_nan=False),flush=True)


if __name__=='__main__':main()

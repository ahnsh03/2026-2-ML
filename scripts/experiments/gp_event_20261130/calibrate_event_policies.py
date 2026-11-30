"""Calibrate continuous GP review episodes and a separate GT-information gate."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.camera_udp import atomic_json,utc
from quality_estimation.calibrate_recording import conservative_upper_cutoff
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','cal-pack','schema','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--normal-frame-rate',type=float,default=.05)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve calibrated event policies')
    model=SupportAwareReview(a.bundle)
    if model.policy['mode']!='supported_utility'or model.conditioning is not None:
        raise ValueError('this calibrator requires raw GP utility units; preserve a frozen conditional-IoU/context policy')
    if model.kind!='GP'or model.error_kind!='GP'or model.policy['beta']!=0:
        raise ValueError('GP mean review and independent acquisition required')
    receipt=json.loads(a.cal_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt.get('role')!='calibration_only'or receipt['sha256']!=sha256_file(a.cal_pack):
        raise ValueError('verified separate Cal data required')
    if receipt.get('rgb_input_transform')!=model.spec.get('training_rgb_input_transform'):
        raise ValueError('calibration camera encoding differs from the GP fit')
    with np.load(a.cal_pack)as z:data={k:z[k]for k in z.files}
    if len(np.unique(data['site']))<2:raise ValueError('at least two calibration roads required')
    schema=json.loads(a.schema.read_text())
    error,_=model.errors.predict(feature_matrix(data,schema,model.error_columns),observation=False)
    score=error@model.weights
    target=support_aware_targets(data['counts']);normal=~target['error_targets'].any(1)
    entry=conservative_upper_cutoff(score[normal],a.normal_frame_rate)
    exit_score=float(np.quantile(score[normal],.8))
    if not 0<=exit_score<entry:raise ValueError('normal Cal does not support a finite positive hysteresis band')
    _,cov=model.model.predict(feature_matrix(data,schema,model.quality_columns),observation=False)
    noise=float(model.model.noise_variance*model.model.y_scale_[0]**2)
    information=.5*np.log1p(np.maximum(cov[:,0,0],0)/noise)
    common=dict(created_utc=utc(),perception_checkpoint_sha256=model.identity['checkpoint_sha256'],
        bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        calibration_pack_sha256=sha256_file(a.cal_pack),schema_sha256=sha256_file(a.schema),
        source_sha256=sha256_file(Path(__file__)),uses_online_ground_truth=False,automatic_training_admission=False)
    recording=dict(common,version='review-recording-policy-1',entry_score=entry,exit_score=exit_score,
        exit_consecutive_frames=3,consecutive_frames=2,cooldown_seconds=0.,maximum_prediction_gap_seconds=3.,
        continuous_failure_recording=True,
        review_policy_sha256=sha256_file(a.bundle/'policy.json'),
        priority_definition='untruncated GP supported-error mean @ [1,.25,.5]; uncertainty is a separate GT-audit request',
        score_definition='supported-error weighted review utility, not a probability or IoU',
        calibration=dict(calibration_rows=len(score),normal_rows=int(normal.sum()),
            normal_frame_trigger_rate=float((score[normal]>=entry).mean()),
            error_frame_trigger_rate=float((score[~normal]>=entry).mean()),target_normal_frame_rate=a.normal_frame_rate,
            exit_normal_quantile=.8,
            scope='Pointwise finite-sample calibration; temporal hysteresis and continuous segment rates require live evaluation. No safety false-alarm guarantee.'),
        recording_semantics='Start after consecutive high scores, extend through a persistent episode, roll bounded segments without losing the prebuffer, end after consecutive low scores and post-context.')
    audit=dict(common,version='GP-label-acquisition-policy-1',enabled=True,
        information_gain_threshold_nats=float(np.quantile(information,.95)),
        cooldown_seconds=60.,quota_period_seconds=600.,maximum_requests_per_period=4,consecutive_frames=2,
        pending_anchor_limit=16,calibration_rows=len(information),
        criterion='0.5*log(1+conditional latent whole-IoU variance/assumed GP residual-noise variance in IoU-squared units)',
        noise_variance_assumption='Fitted GP residual noise, not measured GT annotation noise; no GT is observed online.',
        declares_perception_failure=False,GT_labels_observed_online=False,
        scope='Independent annotation exploration. Recorded review/audit anchors are planned future labels; acquisition covariance discounts their redundancy, while predictive means stay frozen until offline GT/refitting.')
    a.output.mkdir(parents=True)
    atomic_json(a.output/'recording_policy.json',recording)
    atomic_json(a.output/'exploration_policy.json',audit)
    print(json.dumps(dict(entry=entry,exit=exit_score,information_threshold=audit['information_gain_threshold_nats'],normal_rows=int(normal.sum())),allow_nan=False))


if __name__=='__main__':main()

"""Bind a context-normalized entry gate to separate Cal and existing clip hysteresis."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.event_recording import ReviewTrigger
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import PHOTO_COLUMNS
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.tolerant_review import tolerant_targets
from quality_estimation.review_target_registry import targets_for_pack,normal_mask


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','cal-pack','target-pack','environment','schema','reference-policy','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve frozen recording policies')
    model=SupportAwareReview(a.bundle)
    if model.conditioning is None:raise ValueError('explicit context-normalized gate required')
    receipt=json.loads(a.cal_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt.get('role')!='calibration_only'or receipt['sha256']!=sha256_file(a.cal_pack):
        raise ValueError('separate unchanged Cal population required')
    if receipt['schema_sha256']!=sha256_file(a.schema):raise ValueError('Cal feature schema differs')
    tr=json.loads(a.target_pack.with_suffix('.json').read_text())
    if tr['sha256']!=sha256_file(a.target_pack)or tr['perception_identity']!=model.identity:
        raise ValueError('Cal target identity differs')
    if (model.conditioning['calibration_pack_sha256']!=sha256_file(a.cal_pack)or
        model.conditioning['calibration_target_pack_sha256']!=sha256_file(a.target_pack)):
        raise ValueError('recording policy Cal differs from the fitted context references')
    with np.load(a.cal_pack)as z:data={k:z[k]for k in z.files}
    with np.load(a.target_pack)as z:
        for key in ['ids','input_pixel_sha256','counts']:
            if not np.array_equal(data[key],z[key]):raise ValueError('Cal targets do not match input')
        target=targets_for_pack(z,model.conditioning.get('normal_recipe','stats_r1'))
    with np.load(a.environment)as z:
        for key in ['ids','input_pixel_sha256']:
            if not np.array_equal(data[key],z[key]):raise ValueError('Cal RGB context differs')
        if z['columns'].tolist()!=model.environment.hist_columns:raise ValueError('Cal context order differs')
        hist=z['X']
    schema=json.loads(a.schema.read_text())
    env=np.c_[hist,data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
    prediction=model.predict(feature_matrix(data,schema,model.columns),env)
    normal=normal_mask(target);critical=target['error_targets'][:,[0,2]].astype(bool).any(1)
    unknown=~normal&~critical;triggered=prediction['review_score']>=1.
    if normal.sum()<30:raise ValueError('insufficient review-normal Cal support')
    old=json.loads(a.reference_policy.read_text())
    policy={key:old[key]for key in ['version','consecutive_frames','cooldown_seconds',
        'maximum_prediction_gap_seconds','exit_consecutive_frames','continuous_failure_recording','recording_semantics']}
    policy.update(created_utc=datetime.now(timezone.utc).isoformat(),
        perception_checkpoint_sha256=model.identity['checkpoint_sha256'],
        bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        review_policy_sha256=sha256_file(a.bundle/'policy.json'),
        calibration_pack_sha256=sha256_file(a.cal_pack),calibration_target_pack_sha256=sha256_file(a.target_pack),
        schema_sha256=sha256_file(a.schema),source_sha256=sha256_file(Path(__file__)),
        uses_online_ground_truth=False,automatic_training_admission=False,
        entry_score=1.,exit_score=.9,
        priority_definition='Context-normalized weighted GP mean; optional common near-error override. GP uncertainty remains a separate GT-audit criterion.',
        score_definition='Dimensionless review ratio, not whole-image IoU or a failure probability',
        previous_policy_sha256=sha256_file(a.reference_policy),
        target_definition_sha256=model.spec['review_target_definition_sha256'],
        calibration_normal_target_definition_sha256=model.conditioning['calibration_normal_target_definition_sha256'],
        contextual_grouping=model.conditioning['grouping'],
        calibration=dict(calibration_rows=len(normal),normal_rows=int(normal.sum()),
            normal_frame_trigger_rate=float(triggered[normal].mean()),
            error_frame_trigger_rate=float(triggered[critical].mean())if critical.any()else None,
            unknown_rows=int(unknown.sum()),
            unknown_frame_trigger_rate=float(triggered[unknown].mean())if unknown.any()else None,
            requested_normal_frame_rate=model.conditioning['maximum_cal_normal_rate'],
            scope='Empirical Cal pointwise review rates. Shrinkage, fallback, temporal hysteresis and continuous segments do not provide a groupwise or safety false-alarm guarantee.'),
        operational_revision=dict(version=3,uses_confirmation_GT=False,
            rule='Reuse two-high/three-clear bounded event episodes; normalized entry1 and exit0.9. New native temporal QA is separate.'))
    a.output.write_text(json.dumps(policy,indent=2,allow_nan=False)+'\n')
    ReviewTrigger(policy,dict(perception_checkpoint_sha256=model.identity['checkpoint_sha256'],
        bundle_manifest_sha256=policy['bundle_manifest_sha256']))
    print('MODEL/CONTEXT RECORDING GATE VERIFIED; NOT DEPLOYED',policy['calibration'],flush=True)


if __name__=='__main__':main()

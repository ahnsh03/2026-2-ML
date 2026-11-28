"""Describe what the frozen recording calibration does and does not cover."""
from pathlib import Path
import argparse
import json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.event_recording import recording_priority
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.support_aware_review import SupportAwareReview
try:
    from .select_review import environment_vectors
except ImportError:
    from select_review import environment_vectors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('preserve an existing calibration audit')
    read=lambda path:json.loads(Path(path).read_text())
    ready=read(args.ready);policy_path=Path(ready['recording_policy']);policy=read(policy_path)
    pack=Path(ready['calibration_pack']);bundle=Path(ready['bundles']['primary'])
    if (sha256_file(pack)!=policy['calibration_pack_sha256']
            or sha256_file(bundle/'bundle_manifest.json')!=policy['bundle_manifest_sha256']
            or policy['perception_checkpoint_sha256']!=ready['perception_identity']['checkpoint_sha256']):
        raise ValueError('calibration/model/policy binding differs')
    with np.load(pack)as z:data={key:z[key]for key in z.files}
    model=SupportAwareReview(bundle,perception_identity=ready['perception_identity'])
    schema=read(ready['schema'])
    environment=environment_vectors(data,Path(ready['calibration_environment']),schema,model.environment)
    prediction=model.predict(feature_matrix(data,schema,model.columns),environment)
    score=np.array([recording_priority(dict(review_score=prediction['review_score'][i],
        utility_latent_sd=prediction['utility_latent_sd'][i]),model.policy)for i in range(len(data['ids']))])
    trigger=score>=policy['entry_score'];target=support_aware_targets(data['counts'])
    normal=~target['error_targets'].astype(bool).any(1)
    rate=float(trigger[normal].mean())
    if abs(rate-policy['calibration']['normal_frame_trigger_rate'])>1e-12:
        raise ValueError('actual-runtime calibration rate differs from frozen policy')
    near=target['near'];offroad=target['offroad']['false_positive']
    masks=dict(no_supported_error=normal,near_or_offroad_error=near['error']|offroad,
        far_only_error=~near['error']&~offroad&target['far']['error'],
        retained_near=(near['gt_pixels']>=50)&(near['predicted_pixels']>=50)&~near['error'])
    groups={}
    for name,mask in masks.items():
        groups[name]=dict(rows=int(mask.sum()),frame_trigger_rate=float(trigger[mask].mean())if mask.any()else None,
            roads={str(road):int((mask&(data['site']==road)).sum())for road in np.unique(data['site'])},
            hours={str(int(hour)):int((mask&(data['hour']==hour)).sum())for hour in np.unique(data['hour'])},
            GT_scene_classes={str(int(value)):int((mask&(target['scene_gt_class']==value)).sum())for value in np.unique(target['scene_gt_class'])})
    result=dict(version='frozen-recording-calibration-audit-1',groups=groups,
        normal_roads_with_any_support=sum(v>0 for v in groups['no_supported_error']['roads'].values()),
        entry_score=policy['entry_score'],perception_identity=model.identity,
        calibration_policy_sha256=sha256_file(policy_path),calibration_pack_sha256=sha256_file(pack),
        bundle_manifest_sha256=sha256_file(bundle/'bundle_manifest.json'),source_sha256=sha256_file(Path(__file__)),
        modifies_cutoff=False,uses_confirmation=False,
        scope='Cal-only composition and pointwise trigger diagnostic. No supported error is a label definition, not physical normality. Retained near and other groups may overlap. Two-hit/cooldown/clip rates require a temporal live test.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('FROZEN RECORDING CALIBRATION AUDIT',{key:value['rows']for key,value in groups.items()},flush=True)


if __name__=='__main__':main()

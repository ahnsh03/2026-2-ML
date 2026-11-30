"""Freeze an RGB recording gate from version-matched, separate Cal labels.

This gate requests human/offline review; it never declares operational failure
or admits a frame to training. Score thresholds are not IoU thresholds.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from common.bridge import sha256_file
from .camera_udp import atomic_json, utc
from .region_feature_views import feature_matrix
from .review_targets import support_aware_targets, gaussian_utility
from .spatial_identity import validate_pack_perception
from .support_aware_review import SupportAwareReview

SCORE_TIE_MARGIN = 1e-10


def conservative_upper_cutoff(normal_scores, maximum_rate=.1):
    values = np.asarray(normal_scores, float)
    if values.ndim != 1 or len(values) < 30 or not np.isfinite(values).all() or not 0 < maximum_rate < 1:
        raise ValueError('at least30 finite calibration normals and a valid target rate required')
    rank = min(len(values), math.ceil((len(values)+1)*(1-maximum_rate)))
    # A single nextafter step is too small to distinguish a score tie from
    # harmless dot-product rounding between a Cal batch and live batch1.
    cutoff = float(np.nextafter(np.sort(values)[rank-1], np.inf)) + SCORE_TIE_MARGIN
    if not math.isfinite(cutoff):raise ValueError('calibration cutoff is not finite')
    return cutoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['bundle', 'cal-pack', 'schema', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--normal-frame-rate', type=float, default=.1)
    parser.add_argument('--cal-environment',type=Path,help='RGB histogram pack, required for a quality-probability policy')
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('preserve an existing frozen recording policy')
    model = SupportAwareReview(args.bundle)
    if model.policy['mode']=='conditional_iou':
        raise ValueError('conditional IoU uses its frozen model-bound margin gate; calibrate the source references before building the recording policy')
    receipt = json.loads(args.cal_pack.with_suffix('.json').read_text())
    if receipt.get('role')!='calibration_only':raise ValueError('recording thresholds require an explicitly separate Cal pack')
    validate_pack_perception(receipt, model.identity, 'model_state_dict')
    if receipt.get('rgb_input_transform',{'kind':'native'})!=model.spec.get('training_rgb_input_transform',{'kind':'native'}):
        raise ValueError('recording calibration camera encoding differs')
    if receipt['sha256'] != sha256_file(args.cal_pack): raise ValueError('calibration pack changed')
    with np.load(args.cal_pack) as source: data = {k: source[k] for k in source.files}
    if len(np.unique(data['site'])) < 2: raise ValueError('separate calibration road segments required')
    schema = json.loads(args.schema.read_text())
    x = feature_matrix(data, schema, model.error_columns)
    if model.policy['mode']=='supported_utility':
        if model.error_kind == 'GP':
            mean, covariance = model.errors.predict(x, observation=False)
            score, sd = gaussian_utility(mean, covariance, model.weights)
        else:score=np.column_stack([m.predict(x) for m in model.errors])@model.weights;sd=np.zeros(len(x))
        score=score+float(model.policy['beta'])*sd
    else:
        if args.cal_environment is None:raise ValueError('quality-probability recording calibration requires RGB environment descriptors')
        from .scene_environment import PHOTO_COLUMNS
        with np.load(args.cal_environment)as h:
            if h['ids'].tolist()!=data['ids'].tolist():raise ValueError('calibration environment IDs differ')
            if 'input_pixel_sha256'in data and('input_pixel_sha256'not in h.files or h['input_pixel_sha256'].tolist()!=data['input_pixel_sha256'].tolist()):raise ValueError('calibration environment encoding pixels differ')
            names=h['columns'].tolist();hist=h['X'][:,[names.index(n)for n in model.environment.hist_columns]]
        environment=np.c_[hist,data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
        score=model.predict(feature_matrix(data,schema,model.columns),environment)['review_score']
    targets = support_aware_targets(data['counts'])['error_targets']
    normal = ~targets.astype(bool).any(1)
    cutoff = conservative_upper_cutoff(score[normal], args.normal_frame_rate)
    if cutoff < 0: cutoff = 0.
    predicted = score >= cutoff
    report = dict(calibration_rows=len(score), normal_rows=int(normal.sum()),
        normal_frame_trigger_rate=float(predicted[normal].mean()),
        error_frame_trigger_rate=float(predicted[~normal].mean()) if (~normal).any() else None,
        target_normal_frame_rate=args.normal_frame_rate,
        scope='Finite-sample upper score quantile on offline-defined normal Cal frames. Consecutive gating and temporal dependence mean clip rates require live evaluation. This is not a safety false-alarm guarantee.')
    policy = dict(version='review-recording-policy-1', created_utc=utc(),
        perception_checkpoint_sha256=model.identity['checkpoint_sha256'],
        bundle_manifest_sha256=sha256_file(args.bundle/'bundle_manifest.json'),
        entry_score=cutoff, floating_point_score_tie_margin=SCORE_TIE_MARGIN,
        consecutive_frames=2, cooldown_seconds=30.,
        maximum_prediction_gap_seconds=3., calibration=report,
        calibration_pack_sha256=sha256_file(args.cal_pack), schema_sha256=sha256_file(args.schema),
        source_sha256=sha256_file(Path(__file__)), uses_online_ground_truth=False,
        review_policy_sha256=sha256_file(args.bundle/'policy.json'),
        environment_calibration_sha256=sha256_file(args.cal_environment)if args.cal_environment else None,
        priority_definition='review_score + beta * utility_latent_sd for supported utility; empirical low-quality score otherwise',
        automatic_training_admission=False, score_definition='supported-error weighted utility, not a probability or IoU')
    atomic_json(args.output, policy)
    print(json.dumps(policy, allow_nan=False))


if __name__ == '__main__': main()

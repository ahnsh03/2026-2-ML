"""Offline engineering review targets with explicit image-grid tolerance.

This does not change raw IoU, prove physical visibility, or run with online GT.
Separate GT-hit and prediction-hit totals avoid inventing a common TP count.
"""
import cv2
import numpy as np
from .review_targets import IMAGE_BANDS, UTILITY_WEIGHTS


def tolerant_review_definition(radius=1, target_mode='continuous_severity'):
    if radius not in [0, 1, 2] or target_mode not in ['continuous_severity', 'binary_events']:
        raise ValueError('unsupported tolerance review recipe')
    names = (['near_tolerant_deficit', 'far_tolerant_deficit', 'offroad_tolerant_fp_deficit']
             if target_mode == 'continuous_severity' else
             ['near_tolerant_error', 'far_tolerant_error', 'offroad_tolerant_fp'])
    return dict(version='tolerance-aware-review-target-definition-1',
                profile='roi9-front-v1', count_grid_hw=[360, 640],
                radius=radius, neighborhood='square; each image axis at most radius pixels',
                support_pixels=50, evaluation_correct_fraction=.8, target_mode=target_mode,
                stats_columns=['GT_total', 'GT_matched', 'prediction_total', 'prediction_matched'],
                bands={k: list(v) for k, v in IMAGE_BANDS.items()}, error_target_names=names,
                whole_frame_target='unchanged white+yellow raw-GT lane IoU',
                scope='Engineering review tolerance; no pixel is removed by brightness. Not physical visibility truth or lane-control accuracy.')


def tolerant_statistics(prediction, truth, regions, radius=1):
    if radius not in [0, 1, 2]:
        raise ValueError('bounded image-grid tolerance required')
    prediction, truth = np.asarray(prediction, bool), np.asarray(truth, bool)
    regions = np.asarray(regions)
    if prediction.shape != (360, 640) or truth.shape != prediction.shape or regions.shape != truth.shape:
        raise ValueError('aligned640x360 masks and ROI9 required')
    if regions.min() < 0 or regions.max() > 8:
        raise ValueError('ROI9 required')
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    dilated_pred = cv2.dilate(prediction.astype(np.uint8), kernel).astype(bool)
    dilated_gt = cv2.dilate(truth.astype(np.uint8), kernel).astype(bool)
    return np.stack([np.bincount(regions[m], minlength=9) for m in [
        truth, truth & dilated_pred, prediction, prediction & dilated_gt]], axis=1)


def tolerant_targets(statistics, support_pixels=50, correct_fraction=.8):
    values = np.asarray(statistics)
    if values.ndim != 3 or values.shape[1:] != (9, 4) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('finite nonnegative ROI9 tolerant statistics required')
    if (values[:, :, 1] > values[:, :, 0]).any() or (values[:, :, 3] > values[:, :, 2]).any():
        raise ValueError('matched support exceeds total support')
    if support_pixels <= 0 or not 0 < correct_fraction < 1:
        raise ValueError('invalid tolerant target support')
    def band(indices):
        gt, gh, pred, ph = values[:, indices].sum(1).T
        missed = (gt >= support_pixels) & (gh < correct_fraction * gt)
        false = (pred >= support_pixels) & (ph < correct_fraction * pred)
        miss_fraction = np.divide(gt - gh, gt, out=np.zeros(len(gt)), where=gt >= support_pixels)
        false_fraction = np.divide(pred - ph, pred, out=np.zeros(len(pred)), where=pred >= support_pixels)
        return dict(gt_pixels=gt, predicted_pixels=pred, false_negative=missed,
                    false_positive=false, error=missed | false,
                    severity=np.maximum(miss_fraction, false_fraction), fp_severity=false_fraction)
    near = band(list(IMAGE_BANDS['near']));far = band(list(IMAGE_BANDS['far']))
    offroad = band(list(IMAGE_BANDS['offroad']))
    errors = np.column_stack([near['error'], far['error'], offroad['false_positive']]).astype(float)
    severity = np.column_stack([near['severity'], far['severity'], offroad['fp_severity']])
    return dict(error_targets=errors, severity=severity, review_utility=errors @ UTILITY_WEIGHTS,
                whole_gt_pixels=values[:, :, 0].sum(1), near=near, far=far, offroad=offroad)

"""Offline RGB/GT visibility proxies, never an online feature or safety label.

The proxy is computed independently of perception predictions. Low-contrast GT
may be excluded from FN support, while predictions outside GT remain FP.
"""
import hashlib
import json
import cv2
import numpy as np


def visibility_definition(contrast=.02, minimum_cnr=0.):
    if not 0 <= contrast <= 1 or not 0 <= minimum_cnr <= 10:
        raise ValueError('invalid visibility-proxy parameters')
    return dict(version='RGB-GT-local-visibility-proxy-1',
                count_grid_hw=[360, 640], gaussian_sigma=3.,
                background_exclusion_kernel=3, contrast=float(contrast),
                minimum_cnr=float(minimum_cnr), background_noise_floor=.01,
                contrast_space='max(abs(gray difference), CIELAB DeltaE/100)',
                insufficient_local_support='retain GT, do not excuse errors',
                source='RGB and Semantic GT only; no perception prediction',
                scope='Photometric review proxy, not human visibility truth')


def visibility_definition_sha256(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def visibility_review_definition(proxy='contrast02', target_mode='continuous_severity'):
    options = dict(contrast02=visibility_definition(.02),
                   contrast04=visibility_definition(.04),
                   contrast02_cnr1=visibility_definition(.02, 1.), raw=None)
    if proxy not in options or target_mode not in ['continuous_severity', 'binary_events']:
        raise ValueError('unknown visibility review target recipe')
    names = (['near_visible_deficit', 'far_visible_deficit', 'offroad_fp_deficit']
             if target_mode == 'continuous_severity' else
             ['near_visible_supported_error', 'far_visible_supported_error', 'offroad_supported_fp'])
    return dict(version='visibility-review-target-definition-1', profile='roi9-front-v1',
                count_grid_hw=[360, 640], visibility_proxy=options[proxy], proxy_name=proxy,
                support_pixels=50, evaluation_correct_fraction=.8, target_mode=target_mode,
                error_target_names=names, whole_frame_target='unchanged white+yellow raw-GT lane IoU',
                counts='TP/FN on retained GT; predictions outside all GT remain FP; predictions on excluded GT ignored',
                target='max(supported FN fraction, supported FP fraction); offroad supported FP fraction'
                if target_mode == 'continuous_severity' else 'supported recall or precision below0.8',
                scope='Offline photometric review targets, not human-validated physical visibility or safety labels')


def local_visibility_cues(rgb, gt):
    rgb = np.asarray(rgb)
    gt = np.asarray(gt, bool)
    if rgb.shape != (360, 640, 3) or gt.shape != (360, 640):
        raise ValueError('visibility requires aligned640x360 RGB and GT')
    if rgb.dtype != np.uint8:
        raise ValueError('RGB must retain decoded uint8 values')
    image = rgb.astype(np.float32) / 255.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lane = gt.astype(np.float32)
    background = (cv2.dilate(gt.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0).astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 3., borderType=cv2.BORDER_REFLECT)
    lg, bg = blur(lane), blur(background)
    sufficient = (lg >= .01) & (bg >= .1)
    lane_gray = blur(gray * lane) / np.maximum(lg, 1e-6)
    background_gray = blur(gray * background) / np.maximum(bg, 1e-6)
    noise = np.sqrt(np.maximum(blur(gray**2 * background) / np.maximum(bg, 1e-6) - background_gray**2, 0))
    lane_lab = blur(lab * lane[:, :, None]) / np.maximum(lg[:, :, None], 1e-6)
    background_lab = blur(lab * background[:, :, None]) / np.maximum(bg[:, :, None], 1e-6)
    contrast = np.maximum(abs(lane_gray - background_gray),
                          np.linalg.norm(lane_lab - background_lab, axis=2) / 100.)
    cnr = abs(lane_gray - background_gray) / np.maximum(noise, .01)
    return dict(contrast=contrast, cnr=cnr, sufficient=sufficient)


def visible_gt_mask(gt, cues, spec):
    expected = visibility_definition(spec['contrast'], spec['minimum_cnr'])
    if spec != expected:
        raise ValueError('visibility proxy definition changed')
    keep = ((cues['contrast'] >= spec['contrast']) &
            (cues['cnr'] >= spec['minimum_cnr'])) | ~cues['sufficient']
    return np.asarray(gt, bool) & keep


def visibility_counts(pred, gt, visible_gt, regions):
    pred, gt, visible_gt = [np.asarray(x, bool) for x in (pred, gt, visible_gt)]
    regions = np.asarray(regions)
    if any(x.shape != regions.shape for x in (pred, gt, visible_gt)) or np.any(visible_gt & ~gt):
        raise ValueError('visibility mask must be a subset of aligned GT')
    if regions.min() < 0 or regions.max() > 8:
        raise ValueError('ROI9 regions required')
    # Invisible GT is unknown, not a negative label. All non-GT predictions
    # remain FP, including in dark scenes or unmarked intersections.
    return np.stack([np.bincount(regions[mask], minlength=9) for mask in
                     [pred & visible_gt, pred & ~gt, ~pred & visible_gt]], axis=1)


def visible_error_severity(counts, support_pixels=50):
    """Bounded continuous deficits; no GT-support means no FN evidence.

    Precision uses only valid predicted pixels: predictions on invisible GT
    are ignored, while all predictions outside GT remain false positives.
    """
    counts = np.asarray(counts)
    if counts.ndim != 3 or counts.shape[1:] != (9, 3) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('finite nonnegative ROI9 counts required')
    if support_pixels <= 0:
        raise ValueError('positive support required')
    def band(indices):
        tp, fp, fn = counts[:, indices].sum(1).T
        gt, pred = tp + fn, tp + fp
        missed = np.divide(fn, gt, out=np.zeros(len(gt)), where=gt >= support_pixels)
        false = np.divide(fp, pred, out=np.zeros(len(pred)), where=pred >= support_pixels)
        return np.maximum(missed, false), false
    near, _ = band([6, 7]);far, _ = band([4, 5]);_, offroad = band([0, 1, 2, 3, 8])
    return np.column_stack([near, far, offroad])

import numpy as np
from quality_estimation.tolerant_review import tolerant_statistics, tolerant_targets


def test_one_axis_one_pixel_shift_is_allowed_without_exempting_whole_miss():
    gt = np.zeros((360, 640), bool);gt[250:300, 300] = True
    shifted = np.zeros_like(gt);shifted[250:300, 301] = True
    regions = np.full(gt.shape, 6)
    exact = tolerant_targets(tolerant_statistics(shifted, gt, regions, 0)[None])
    relaxed = tolerant_targets(tolerant_statistics(shifted, gt, regions, 1)[None])
    missing = tolerant_targets(tolerant_statistics(np.zeros_like(gt), gt, regions, 1)[None])
    assert exact['near']['error'][0]
    assert not relaxed['near']['error'][0]
    assert missing['near']['false_negative'][0]
    assert missing['severity'][0, 0] == 1.


def test_empty_intersection_hallucination_is_not_excused():
    gt = np.zeros((360, 640), bool);pred = gt.copy();pred[250:310, 300] = True
    result = tolerant_targets(tolerant_statistics(pred, gt, np.full(gt.shape, 6), 1)[None])
    assert result['near']['false_positive'][0]
    assert result['severity'][0, 0] == 1.


def test_radius_zero_matches_exact_precision_and_recall_counts():
    gt = np.zeros((360, 640), bool);gt[250:300, 300:303] = True
    pred = np.zeros_like(gt);pred[250:280, 301:304] = True
    stat = tolerant_statistics(pred, gt, np.full(gt.shape, 6), 0)
    tp = (pred & gt).sum()
    assert stat[6].tolist() == [gt.sum(), tp, pred.sum(), tp]

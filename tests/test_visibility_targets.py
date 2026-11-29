import numpy as np
from quality_estimation.visibility_targets import (
    local_visibility_cues, visible_gt_mask, visibility_definition, visibility_counts,
    visible_error_severity)


def test_invisible_gt_does_not_hide_outside_false_positives():
    gt = np.array([[1, 1, 0, 0]], bool)
    pred = np.array([[1, 0, 1, 0]], bool)
    visible = np.array([[0, 0, 0, 0]], bool)
    result = visibility_counts(pred, gt, visible, np.zeros(gt.shape, int))
    assert result[0].tolist() == [0, 1, 0]


def test_all_visible_reproduces_original_counts():
    gt = np.array([[1, 1, 0, 0]], bool)
    pred = np.array([[1, 0, 1, 0]], bool)
    result = visibility_counts(pred, gt, gt, np.zeros(gt.shape, int))
    assert result[0].tolist() == [1, 1, 1]


def test_correct_empty_intersection_has_no_error_pixels():
    empty = np.zeros((3, 3), bool)
    assert not visibility_counts(empty, empty, empty, np.zeros((3, 3), int)).any()


def test_bright_paint_is_retained_but_flat_dark_gt_is_uncertain():
    gt = np.zeros((360, 640), bool);gt[200:300, 310:316] = True
    dark = np.full((360, 640, 3), 10, np.uint8)
    spec = visibility_definition(.02)
    cues = local_visibility_cues(dark, gt)
    assert not visible_gt_mask(gt, cues, spec).any()
    bright = dark.copy();bright[gt] = 220
    assert np.array_equal(visible_gt_mask(gt, local_visibility_cues(bright, gt), spec), gt)


def test_insufficient_local_background_cannot_excuse_ground_truth():
    gt = np.ones((360, 640), bool)
    rgb = np.full((360, 640, 3), 10, np.uint8)
    assert visible_gt_mask(gt, local_visibility_cues(rgb, gt), visibility_definition()).all()


def test_continuous_severity_distinguishes_partial_and_complete_miss():
    counts = np.zeros((2, 9, 3))
    counts[0, 6] = [80, 0, 20]
    counts[1, 6] = [0, 0, 100]
    assert np.allclose(visible_error_severity(counts)[:, 0], [.2, 1.])


def test_continuous_severity_keeps_unmarked_intersection_false_positives():
    counts = np.zeros((1, 9, 3));counts[0, 6] = [0, 60, 0]
    assert visible_error_severity(counts)[0, 0] == 1.

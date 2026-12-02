import numpy as np
import pytest
from quality_estimation.headroom_coverage import group_reference, headroom_coverage


def test_reference_uses_fitting_membership_and_sparse_group_fallback():
    references, fallback = group_reference([.8, .9, .1], [0, 0, 1], minimum_count=2)
    assert references[0] == pytest.approx(.89)
    assert references[1] == fallback


def test_environment_floor_and_epistemic_penalty_change_priority():
    # Night's low absolute IoU need not have the largest quality opportunity.
    chosen, p = headroom_coverage(['night', 'day', 'unsupported'], [.2, .6, .1],
                                 [.02, .01, .8], [.3, .9, .9], [[0], [1], [2]], 1)
    assert chosen.tolist() == [1]
    assert p[0] < p[1] and p[2] < p[1]


def test_coverage_avoids_redundant_high_priority_duplicates():
    selected, _ = headroom_coverage(['a', 'b', 'c'], [.1, .1, .2], [0]*3,
                                    [.9]*3, [[0, 0], [0, 0], [5, 5]], 2)
    assert selected.tolist() == [0, 2]


def test_exact_budget_and_stable_ties_even_when_all_features_identical():
    args = (['c', 'a', 'b'], [.2]*3, [0]*3, [.9]*3, [[0], [0], [0]], 3)
    a, _ = headroom_coverage(*args)
    b, _ = headroom_coverage(*args)
    assert a.tolist() == [1, 2, 0]
    assert np.array_equal(a, b)


@pytest.mark.parametrize('x', [[[float('nan')]], [[]]])
def test_invalid_features_are_not_silently_selected(x):
    with pytest.raises(ValueError):
        headroom_coverage(['a'], [.2], [0], [.8], x, 1)


def test_negative_uncertainty_and_duplicate_membership_rejected():
    with pytest.raises(ValueError):
        headroom_coverage(['a'], [.2], [-.1], [.8], [[0]], 1)
    with pytest.raises(ValueError):
        headroom_coverage(['a', 'a'], [.2]*2, [0]*2, [.8]*2, [[0], [1]], 1)

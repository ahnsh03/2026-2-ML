import numpy as np
import pytest
from quality_estimation.early_stage_selection import admission_orders, balanced_order


def test_capacity_fallback_and_nested_admissions_preserve_every_sample():
    ids = np.array(['a', 'b', 'c', 'd', 'e', 'f'])
    groups = np.array([0, 1, 1, 1, 2, 2])
    orders = admission_orders(ids, np.array([.9, .8, .1, .7, .6, .2]), groups, seed=12)
    for order in orders.values():
        assert sorted(order.tolist()) == list(range(6))
        assert set(order[:3]).issubset(order[:5])
    for name in ['GPBalanced', 'RGBBalancedRandom']:
        assert sorted(groups[orders[name][:3]].tolist()) == [0, 1, 2]
        assert groups[orders[name][3]] != 0


def test_gp_ranks_whole_quality_and_improves_priority_within_fixed_rgb_quotas():
    ids = np.array(['z', 'a', 'b', 'c'])
    q = np.array([.1, .1, .4, .8])
    groups = np.array([0, 0, 1, 1])
    orders = admission_orders(ids, q, groups, seed=3)
    assert ids[orders['GPQuality']].tolist()[:2] == ['a', 'z']
    assert ids[orders['GPBalanced']].tolist()[:2] == ['a', 'b']
    assert np.array_equal(orders['UniformRandom'], admission_orders(ids, q, groups, seed=3)['UniformRandom'])


@pytest.mark.parametrize('quality', [[.1, float('nan')], [-.1, .5], [.5, 1.1]])
def test_invalid_prediction_cannot_silently_select(quality):
    with pytest.raises(ValueError):
        admission_orders(['a', 'b'], quality, [0, 1], seed=0)


def test_duplicate_membership_is_rejected():
    with pytest.raises(ValueError):
        balanced_order(['a', 'a'], [0, 1], seed=0)

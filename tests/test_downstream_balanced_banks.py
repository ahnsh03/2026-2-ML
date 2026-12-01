import numpy as np
from scripts.experiments.downstream_validation_20261202.prepare_banks import balanced_indices


def test_RGB_balancing_redistributes_capacity_without_duplicate_samples():
    groups=np.array([0]*2+[1]*10+[2]*10)
    selected,quota=balanced_indices(groups,12,seed=3)
    assert quota=={'0':2,'1':5,'2':5}
    assert len(selected)==len(set(selected))==12
    np.testing.assert_array_equal(selected,balanced_indices(groups,12,seed=3)[0])


def test_risk_ranking_changes_membership_but_preserves_RGB_quotas():
    groups=np.array([0]*10+[1]*10+[2]*10);scores=np.arange(30,dtype=float)
    selected,quota=balanced_indices(groups,6,scores=scores)
    assert quota=={'0':2,'1':2,'2':2}
    assert set(selected)=={8,9,18,19,28,29}

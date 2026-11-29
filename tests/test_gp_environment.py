import numpy as np
import pytest

from quality_estimation.gp_environment import quality_metrics


def test_quality_macro_preserves_unequal_site_sizes():
    m=quality_metrics(np.zeros(4),np.array([0.,0.,0.,1.]),np.full(4,.1),np.array(['a','a','a','b']))
    assert m['mae']==.25
    assert m['macro_mae']==.5
    assert m['gaussian90_coverage']==.75
    assert m['gaussian90_macro_coverage']==.5


def test_gaussian_reference_interval_uses_raw_mean_before_clipping():
    # Clipping the mean first would widen the first interval toward the true IoU.
    m=quality_metrics(np.array([.1,.9]),np.array([-.5,1.5]),np.full(2,.1),np.array(['a','a']))
    assert m['mae']==pytest.approx(.1)
    assert m['gaussian90_width']==0
    assert m['gaussian90_coverage']==0


def test_invalid_sd_rejected_and_undefined_truth_excluded():
    with pytest.raises(ValueError):
        quality_metrics([.5],[.5],[-.1],['a'])
    m=quality_metrics([.5,np.nan],[.5,.8],[.1,.1],['a','b'])
    assert m['rows']==1
    assert m['mae']==0
    assert m['sd_error_spearman']is None

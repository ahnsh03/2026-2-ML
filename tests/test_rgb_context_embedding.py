import numpy as np
import pytest
from quality_estimation.rgb_context_embedding import rgb_context_embedding


def inputs():
    rng = np.random.default_rng(3)
    hist = rng.random((8, 4));photo = rng.random((8, 4))
    presence = np.tile([.2, .8], (8, 1))
    transforms = dict(hist_mean=np.zeros(4), hist_scale=np.ones(4),
                      pca_mean=np.zeros(4), pca_components=np.eye(4),
                      pca_variance=np.ones(4), photo_mean=np.zeros(4), photo_scale=np.ones(4))
    return hist, photo, presence, transforms


def test_unsupervised_embedding_does_not_depend_on_presence_classifier():
    hist, photo, presence, t = inputs()
    a = rgb_context_embedding(hist, photo, presence, t, 'photometric_pca8')
    b = rgb_context_embedding(hist, photo, presence[:, ::-1], t, 'photometric_pca8')
    assert np.array_equal(a, b)
    assert a.shape == (8, 8)


def test_presence_is_a_separate_explicit_component():
    hist, photo, presence, t = inputs()
    a = rgb_context_embedding(hist, photo, presence, t, 'photometric_presence_pca10')
    b = rgb_context_embedding(hist, photo, presence[:, ::-1], t, 'photometric_presence_pca10')
    assert np.array_equal(a[:, :8], b[:, :8])
    assert not np.array_equal(a[:, 8:], b[:, 8:])


def test_nan_context_is_rejected():
    hist, photo, presence, t = inputs();hist[0, 0] = np.nan
    with pytest.raises(ValueError):
        rgb_context_embedding(hist, photo, presence, t, 'photometric_pca8')

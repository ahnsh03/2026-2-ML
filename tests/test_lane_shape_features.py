import numpy as np
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.lane_shape_features import extract_lane_shape,ordered_features
from quality_estimation.selected_region_features import extract_selected_features


def test_thick_prediction_has_larger_radius_and_run_width():
    profile=SpatialProfile.load();n=profile.native[::2,::2]
    ys,xs=np.where(n==6);x=int(np.median(xs));y0=int(np.quantile(ys,.2));y1=int(np.quantile(ys,.8))
    thin=np.zeros((360,640),bool);thin[y0:y1,x:x+3]=True
    thick=np.zeros_like(thin);thick[y0:y1,x:x+13]=True
    a=extract_lane_shape(thin,profile);b=extract_lane_shape(thick,profile)
    assert b[0]>a[0]and b[1]>a[1]and b[3]>a[3]
    assert np.isfinite(extract_lane_shape(np.zeros_like(thin),profile)).all()


def test_runtime_uses_exact_same_mask_shape_recipe():
    profile=SpatialProfile.load();rng=np.random.default_rng(301130)
    logits=rng.uniform(size=(4,384,640)).astype(np.float32);p=logits/logits.sum(0)
    mask=np.isin(p[:,12:372].argmax(0),(1,2))
    direct=extract_lane_shape(mask,profile)
    selected=extract_selected_features(np.zeros((720,1280,3),np.uint8),None,profile,
        ordered_features(),marking_probability=p)
    np.testing.assert_array_equal(direct,selected)

import numpy as np
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.prediction_component_features import extract_prediction_components,ordered_features as components
from quality_estimation.prediction_rgb_features import extract_prediction_RGB,ordered_features as agreement
from quality_estimation.selected_region_features import extract_selected_features


def test_horizontal_marking_descriptor_differs_from_vertical_and_runtime_matches():
    profile=SpatialProfile.load()
    ys,xs=np.where(profile.native[::2,::2]==6);x=int(np.median(xs));y=int(np.median(ys))
    horizontal=np.zeros((360,640),bool);horizontal[y:y+3,x:x+30]=True
    vertical=np.zeros_like(horizontal);vertical[y-10:y+10,x:x+3]=True
    h=extract_prediction_components(horizontal,profile);v=extract_prediction_components(vertical,profile)
    assert h[0]>v[0]and v[1]>h[1]
    rgb=np.zeros((720,1280,3),np.uint8);rgb[2*y:2*y+6,2*x:2*x+60]=255
    p=np.zeros((4,384,640),np.float32);p[0]=1;p[0,12:372][horizontal]=0;p[1,12:372][horizontal]=1
    direct=np.r_[h,extract_prediction_RGB(rgb,horizontal,profile)]
    runtime=extract_selected_features(rgb,None,profile,components()+agreement(),marking_probability=p)
    np.testing.assert_array_equal(direct,runtime)
    assert extract_prediction_RGB(rgb,horizontal,profile)[2]>.9


def test_no_prediction_does_not_invent_pixel_statistics():
    profile=SpatialProfile.load();mask=np.zeros((360,640),bool)
    out=extract_prediction_RGB(np.zeros((720,1280,3),np.uint8),mask,profile)
    np.testing.assert_array_equal(out,np.zeros(6,np.float32))
    np.testing.assert_array_equal(extract_prediction_components(mask,profile),np.zeros(6,np.float32))

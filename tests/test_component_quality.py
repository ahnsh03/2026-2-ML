import numpy as np
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.component_quality import extract_components,component_FP_targets,aggregate_component_GP,FEATURES
from quality_estimation.spatial_gp import SpatialQualityGP


def fixture(mask):
    p=np.zeros((4,360,640),np.float32);p[0]=1;p[0][mask]=0;p[1][mask]=1
    return np.zeros((720,1280,3),np.uint8),p,SpatialProfile.load()


def test_every_near_predicted_pixel_and_GT_match_is_preserved():
    profile=SpatialProfile.load();near=np.isin(profile.native[::2,::2],[6,7])
    y,x=np.where(near);mask=np.zeros((360,640),bool)
    mask[y[::29],x[::29]]=True
    rgb,p,_=fixture(mask);c=extract_components(rgb,p,profile,maximum_components=8)
    assert len(c.X)<=8 and len(FEATURES)==c.X.shape[1]
    assert c.areas.sum()==mask.sum()
    error,hit=component_FP_targets(c,mask)
    np.testing.assert_array_equal(hit,c.areas);np.testing.assert_array_equal(error,np.zeros(len(c.X)))
    error,hit=component_FP_targets(c,np.zeros_like(mask))
    np.testing.assert_array_equal(error,np.ones(len(c.X)))


def test_empty_predictions_have_no_component_FP_support():
    rgb,p,profile=fixture(np.zeros((360,640),bool));c=extract_components(rgb,p,profile)
    assert c.X.shape==(0,26)and c.areas.size==0


def test_pixel_weighted_uncertainty_keeps_cross_component_covariance():
    rng=np.random.default_rng(301130);x=rng.normal(size=(15,3));y=rng.uniform(size=(15,1))
    m=SpatialQualityGP().fit(x,y);q=np.repeat(x[:1]+.1,2,axis=0)
    expected_mean,cov=m.predict(q,observation=False)
    np.testing.assert_allclose(m.predict_mean(q),expected_mean,atol=1e-12)
    result=aggregate_component_GP(m,q,[40,60],uncertainty=True)
    assert result['supported']
    np.testing.assert_allclose(result['raw_FP_fraction_mean'],expected_mean[0,0],atol=1e-12)
    # Identical component queries are perfectly posterior-correlated. Treating
    # them as independent would incorrectly shrink the aggregate variance.
    np.testing.assert_allclose(result['FP_fraction_latent_sd']**2,cov[0,0,0],atol=1e-12)


def test_frame_FP_boundary_uses_integer_matched_support():
    from scripts.experiments.visibility_cycle_20261130.fit_component_gp import frame_targets
    pack=dict(offsets=np.array([0,2,3,3]),areas=np.array([50,50,80]),
              matched=np.array([40,40,63]))
    fraction,pixels,event=frame_targets(pack)
    np.testing.assert_allclose(fraction,[.2,17/80,0])
    np.testing.assert_array_equal(pixels,[100,80,0])
    np.testing.assert_array_equal(event,[False,True,False])


def test_component_sampling_never_uses_held_out_images():
    from scripts.experiments.visibility_cycle_20261130.fit_component_gp import sample_components
    offsets=np.array([0,3,6,9,12]);areas=np.arange(1,13)
    metadata=dict(group=np.array(['a','b','c','d']),weather=np.array([0,1,2,3]),hour=np.array([5,7,13,21]))
    selected=sample_components(offsets,areas,metadata,np.array([1,3]),4,301130)
    owner=np.repeat(np.arange(4),np.diff(offsets))
    assert len(selected)==4 and len(set(selected.tolist()))==4
    assert set(owner[selected].tolist())=={1,3}

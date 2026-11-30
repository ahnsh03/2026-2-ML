"""Portable appearance groups preserve semantic order and reject invalid state."""
import json
import hashlib
import numpy as np
import pytest

from quality_estimation.compact_environment import (
    VERSION, VIEWS, DESCRIPTOR_NAMES, descriptor_names, CompactSceneEnvironment,
    assignment, descriptors, raw_columns)
from quality_estimation.scene_environment import load_scene_environment
from quality_estimation.spatial_features import SpatialProfile


def artifact(root, view='illumination4'):
    profile=SpatialProfile.load();d=VIEWS[view]
    centers=np.repeat(np.array([[-1.],[0.],[1.]]),d,1)
    np.savez(root/'compact_state.npz',mean=np.full(d,.5),scale=np.full(d,.25),
             centers=centers,distance_limits=np.full(3,10.))
    spec=dict(version=VERSION,representation=view,ordered_features=raw_columns(view),
        profile=profile.version,regions_sha256=profile.regions_sha256,
        descriptor_names=descriptor_names(view),k=3,appearance_labels=['dark','middle','bright'],
        coarse_brightness_edges=[.35,.65],artifact_sha256={'compact_state.npz':
            hashlib.sha256((root/'compact_state.npz').read_bytes()).hexdigest()})
    (root/'environment_manifest.json').write_text(json.dumps(spec))
    return spec


def test_descriptors_mean_regions_and_named_order():
    names=raw_columns('photometric8');x=np.arange(24,dtype=float).reshape(2,12)
    expected=np.c_[x[:,0],(x[:,1]+x[:,2])/2,x[:,3],(x[:,4]+x[:,5])/2,
                   x[:,6],(x[:,7]+x[:,8])/2,x[:,9],(x[:,10]+x[:,11])/2]
    assert np.array_equal(descriptors(x[:,::-1],names[::-1],'photometric8'),expected)
    with pytest.raises(ValueError):descriptors(x[:,:-1],names[:-1],'photometric8')
    with pytest.raises(ValueError):descriptors(np.full_like(x,np.nan),names,'photometric8')


def test_road_illumination_uses_RGB_distance_contrast_without_NN_or_tags():
    names=raw_columns('road_illumination6')
    x=np.array([[.2,.4,.6,.8,.3,.5,.2,.4,.6,.8]])
    expected=np.array([[.2,.5,.8,.4,.3,.4]])
    np.testing.assert_allclose(descriptors(x[:,::-1],names[::-1],'road_illumination6'),expected)
    np.testing.assert_array_equal(descriptors(x,names,'road_illumination6')[:,:4],
                                  descriptors(x[:,:6],names[:6],'illumination4'))
    assert all('fraction'not in n or 'dark_fraction'in n for n in names)


def test_equal_width_road_and_contrast_views_cannot_exchange_meanings(tmp_path):
    spec=artifact(tmp_path,'road_illumination6')
    model=load_scene_environment(tmp_path)
    raw=np.array([[.2,.4,.6,.8,.3,.5,.2,.4,.6,.8]])
    batch=model.predict(np.r_[raw,raw])
    single=model.predict(raw)
    assert np.array_equal(batch['environment_cluster'][:1],single['environment_cluster'])
    assert not batch['weather_tag_available'].any()
    spec['descriptor_names']=list(DESCRIPTOR_NAMES[:6])
    (tmp_path/'environment_manifest.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='meaning/order'):CompactSceneEnvironment(tmp_path)


@pytest.mark.parametrize('view',['illumination4','photometric6','photometric8'])
def test_raw_runtime_and_factory_share_assignments(tmp_path,view):
    artifact(tmp_path,view);model=load_scene_environment(tmp_path)
    x=np.repeat(np.array([[.25],[.5],[.75]]),len(model.columns),1)
    out=model.predict(x)
    assert out['environment_cluster'].tolist()==[0,1,2]
    assert out['environment_appearance'].tolist()==['dark','middle','bright']
    assert not out['weather_tag_available'].any()
    assert not out['lighting_tag_available'].any()
    assert np.all(out['predicted_lighting']==-1)
    assert not out['expected_near_marking_available'].any()
    assert np.array_equal(out['appearance_bin'],[0,1,2])
    assert not out['environment_ood'].any()


def test_changed_artifact_and_geometry_are_rejected(tmp_path):
    spec=artifact(tmp_path)
    model=CompactSceneEnvironment(tmp_path)
    with (tmp_path/'compact_state.npz').open('ab')as f:f.write(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):model.verify_unchanged()
    artifact(tmp_path);spec['regions_sha256']='0'*64
    (tmp_path/'environment_manifest.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='geometry'):CompactSceneEnvironment(tmp_path)


def test_wrong_order_and_unbounded_cluster_count_are_rejected(tmp_path):
    spec=artifact(tmp_path);spec['ordered_features']=spec['ordered_features'][::-1]
    (tmp_path/'environment_manifest.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='order'):CompactSceneEnvironment(tmp_path)
    for centers in [np.zeros((2,4)),np.zeros((6,4)),np.full((3,4),np.nan)]:
        with pytest.raises(ValueError):assignment(np.zeros((1,4)),np.zeros(4),np.ones(4),centers)


def test_extrapolated_RGB_is_reported_OOD(tmp_path):
    spec=artifact(tmp_path)
    with np.load(tmp_path/'compact_state.npz')as z:state={k:z[k]for k in z.files}
    state['distance_limits']=np.full(3,.1);np.savez(tmp_path/'compact_state.npz',**state)
    spec['artifact_sha256']['compact_state.npz']=hashlib.sha256((tmp_path/'compact_state.npz').read_bytes()).hexdigest()
    (tmp_path/'environment_manifest.json').write_text(json.dumps(spec))
    out=CompactSceneEnvironment(tmp_path).predict(np.array([[0.,0.,0.,1.,1.,1.]]))
    assert out['environment_ood'][0]

"""New policy artifacts bind appearance, GP pair, targets and runtime decisions."""
import json
import numpy as np
import pytest
from common.bridge import sha256_file
from quality_estimation.compact_iou_policy import VERSION,apply_iou_policy
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.tolerant_review import tolerant_review_definition
from quality_estimation.visibility_targets import visibility_definition_sha256
from test_compact_environment import artifact
import test_support_aware_review as support_fixture


def fixture(root):
    x,_,identity=support_fixture.SupportAwareReviewTests().fixture(root)
    names=['hood.intensity','global.lane_fraction']
    for file in ['quality_model.npz','error_model.npz']:
        model=SpatialQualityGP.load(root/file);model.feature_names_=np.array(names)
        (root/file).unlink();model.save(root/file)
    env=root/'environment'
    for path in env.iterdir():path.unlink()
    artifact(env)
    hashes={name:sha256_file(root/name)for name in ['quality_model.npz','error_model.npz']}
    for name in ['policy.json','calibration.json']:
        path=root/name;spec=json.loads(path.read_text());spec['model_sha256']=hashes
        if name=='policy.json':spec.update(mode='conditional_iou',information_fraction=0,information_mode='pointwise')
        path.write_text(json.dumps(spec))
    normal=tolerant_review_definition(1,'binary_events')
    gate=dict(version=VERSION,kind='group_reference',grouping='cluster',
        groups={str(g):dict(eligible=True,predicted_IoU_cutoff=tau)for g,tau in enumerate([.4,.6,.8])},
        common_predicted_IoU_cutoff=.6,minimum_predicted_fraction=0,
        guard_cutoff=.612,quality_margin_scale=.1,guard_margin_scale=.1,quality_strict_comparison_margin=1e-9,
        perception_identity=identity,model_sha256=hashes,utility_weights=[1.,.25,.5],
        environment_manifest_sha256=sha256_file(env/'environment_manifest.json'),
        calibration_normal_target_definition=normal,
        calibration_normal_target_definition_sha256=visibility_definition_sha256(normal))
    (root/'conditional_iou.json').write_text(json.dumps(gate))
    path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
    spec.update(quality_columns=names,error_columns=names,ordered_features=names,conditional_iou_file='conditional_iou.json')
    spec['artifact_sha256']={str(p.relative_to(root)):sha256_file(p)for p in root.rglob('*')if p.is_file()and p!=path}
    path.write_text(json.dumps(spec))
    e=np.repeat(np.array([[.25],[.5],[.75]]),6,1)
    return x,np.tile(e,(12,1)),gate


def rebind(root,relative):
    path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
    spec['artifact_sha256'][relative]=sha256_file(root/relative);path.write_text(json.dumps(spec))


def test_bundle_and_research_apply_exact_same_frozen_rule(tmp_path):
    x,e,gate=fixture(tmp_path);review=SupportAwareReview(tmp_path)
    out=review.predict(x,e);env=review.environment.predict(e)
    expected=apply_iou_policy(out['estimated_iou'],out['utility_raw_mean'],x[:,1],env,gate)
    np.testing.assert_allclose(out['review_score'],expected['review_rank_score'])
    assert np.array_equal(out['review_score']>=1,expected['review_candidate'])
    assert not out['review_score_is_probability'].any()
    assert out['conditional_iou_enabled'].all()
    assert out['review_threshold_used'].all()
    for i in range(len(x)):
        one=review.predict(x[i:i+1],e[i:i+1])
        for key in out:
            if out[key].dtype.kind in 'OUS':assert np.array_equal(one[key],out[key][i:i+1])
            else:np.testing.assert_allclose(one[key],out[key][i:i+1],atol=1e-9)
    assert not out['weather_tag_available'].any()
    review.verify_unchanged()


def test_changed_context_cannot_reuse_thresholds_even_if_inventory_rebound(tmp_path):
    fixture(tmp_path)
    path=tmp_path/'environment/environment_manifest.json';spec=json.loads(path.read_text())
    spec['coarse_brightness_edges']=[.3,.7];path.write_text(json.dumps(spec))
    rebind(tmp_path,'environment/environment_manifest.json')
    with pytest.raises(ValueError,match='different models/appearance/weights'):SupportAwareReview(tmp_path)


def test_GP_uncertainty_cannot_be_added_to_normalized_IoU_margin(tmp_path):
    fixture(tmp_path);path=tmp_path/'policy.json';spec=json.loads(path.read_text());spec['beta']=1
    path.write_text(json.dumps(spec));rebind(tmp_path,'policy.json')
    with pytest.raises(ValueError,match='unmixed score units'):SupportAwareReview(tmp_path)


def test_threshold_change_requires_a_new_artifact_hash(tmp_path):
    fixture(tmp_path);path=tmp_path/'conditional_iou.json';spec=json.loads(path.read_text())
    spec['groups']['0']['predicted_IoU_cutoff']=.9;path.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='artifact changed'):SupportAwareReview(tmp_path)


def test_reported_threshold_group_is_coarse_reference_not_diagnostic_cluster(tmp_path):
    x,e,_=fixture(tmp_path)
    path=tmp_path/'environment/environment_manifest.json';spec=json.loads(path.read_text())
    spec['coarse_brightness_edges']=[.1,.2];path.write_text(json.dumps(spec))
    rebind(tmp_path,'environment/environment_manifest.json')
    path=tmp_path/'conditional_iou.json';gate=json.loads(path.read_text())
    gate.update(grouping='appearance',environment_manifest_sha256=sha256_file(tmp_path/'environment/environment_manifest.json'))
    path.write_text(json.dumps(gate));rebind(tmp_path,'conditional_iou.json')
    out=SupportAwareReview(tmp_path).predict(x,e)
    assert (out['IoU_reference_grouping']=='appearance').all()
    assert np.any(out['appearance_bin']!=out['environment_cluster'])
    assert np.array_equal(out['review_group'],out['appearance_bin'])
    assert np.array_equal(out['IoU_reference_group'],out['appearance_bin'])
    np.testing.assert_array_equal(out['effective_predicted_IoU_cutoff'],.8)


def test_old_event_calibrator_cannot_replace_conditional_score_units(tmp_path,monkeypatch):
    import sys
    from scripts.experiments.gp_event_20261130.calibrate_event_policies import main
    fixture(tmp_path)
    monkeypatch.setattr(sys,'argv',['calibrate_event_policies','--bundle',str(tmp_path),
        '--cal-pack',str(tmp_path/'unused.npz'),'--schema',str(tmp_path/'unused.json'),
        '--output',str(tmp_path/'invalid_calibration')])
    with pytest.raises(ValueError,match='raw GP utility units'):main()

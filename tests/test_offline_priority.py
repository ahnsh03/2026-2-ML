import json
import shutil
from pathlib import Path
import numpy as np
import pytest
from common.bridge import sha256_file
from quality_estimation.offline_priority import (
    OfflineReviewPriority,combine_priority,oracle_macro_ceiling,judge_balanced)
from quality_estimation.component_quality import FEATURES
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception
from quality_estimation.support_aware_review import SupportAwareReview
from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import review_metrics
import test_support_aware_review as support_fixture


def test_registered_priority_uses_unbounded_scores_without_probability_clipping():
    np.testing.assert_allclose(combine_priority([.2,1.4,-.2],[2.,.4,0.]),[1.5,1.4,0.])
    with pytest.raises(ValueError):combine_priority([1.],[float('nan')])
    with pytest.raises(ValueError):combine_priority([1.],[1.],weight=.9)


def test_macro_oracle_obeys_the_selection_budget_rather_than_assuming_recall_one():
    fn=np.arange(100)<50;fp=~fn
    assert oracle_macro_ceiling(dict(near=dict(false_negative=fn,false_positive=fp)))==pytest.approx(.1)


def test_no_oracle_headroom_does_not_turn_a_failed_gain_into_acceptance():
    fn=np.arange(100)<20;fp=(np.arange(100)>=20)&(np.arange(100)<40)
    target=dict(error_targets=np.c_[fn|fp,np.zeros(100,bool),np.zeros(100,bool)],
        near=dict(false_negative=fn,false_positive=fp),whole_gt_pixels=np.ones(100)*100)
    data=dict(hour=np.r_[np.full(70,13),np.full(30,21)],site=np.full(100,'junction'))
    before=np.arange(100)<10;after=(np.arange(100)<5)|((np.arange(100)>=20)&(np.arange(100)<25))
    b=review_metrics(before,data,target);a=review_metrics(after,data,target)
    gates=dict(minimum_critical=20,minimum_each_error_type=20,minimum_macro_gain=.03,
        maximum_union_recall_drop=.03,maximum_visible_FN_recall_drop=.03,
        minimum_random_enrichment=1.5,minimum_group_normals=30,
        maximum_group_normal_selection=.1,maximum_raw_FP_recall_drop=.03)
    result=judge_balanced(dict(fixed_budget=a,raw_fixed_budget=a),
        dict(fixed_budget=b,raw_fixed_budget=b),target,gates)
    assert not result['accepted']
    assert 'registered_gain_has_oracle_headroom'in result['failed_gates']


def test_offline_bundle_matches_scores_ignores_gt_and_keeps_quality_unchanged(tmp_path):
    base=tmp_path/'base';base.mkdir();x,e,identity=support_fixture.SupportAwareReviewTests().fixture(base)
    old=SupportAwareReview(base);root=tmp_path/'priority';root.mkdir()
    event=tmp_path/'event.json';event.write_text(json.dumps(dict(
        bundle_manifest_sha256=sha256_file(base/'bundle_manifest.json'),entry_score=.612)))
    rng=np.random.default_rng(5);cx=rng.normal(size=(len(x),len(FEATURES)))
    gp=SpatialQualityGP().fit(cx,np.linspace(.1,.6,len(x))[:,None])
    gp.feature_names_=np.array(FEATURES);gp.target_names_=np.array(['near_component_unmatched_prediction_fraction_r1'])
    gp.profile_version_=np.array(old.profile.version);gp.regions_sha256_=np.array(old.profile.regions_sha256)
    bind_model_perception(gp,identity,old.spec['perception_weights']);gp.save(root/'component_FP_model.npz')
    shutil.copytree(base/'environment',root/'environment')
    gate=dict(version='RGB-conditioned-review-gate-1',grouping='global',groups={},
        global_entry_score=.2,near_override=False)
    policy=dict(version='offline-review-priority-policy-1',candidate_use='offline_only',
        mode='legacy_FP_max',FP_weight=.75,component_LCB_beta=0.,base_entry_score=.612,component_gate=gate)
    (root/'policy.json').write_text(json.dumps(policy))
    spec=dict(version='offline-review-priority-bundle-1',candidate_use='offline_only',
        perception_identity=identity,base_bundle_repository_path='base',
        base_bundle_manifest_sha256=sha256_file(base/'bundle_manifest.json'),
        base_event_policy_repository_path='event.json',base_event_policy_sha256=sha256_file(event),
        artifact_sha256={str(p.relative_to(root)):sha256_file(p)for p in root.rglob('*')if p.is_file()})
    (root/'bundle_manifest.json').write_text(json.dumps(spec));model=OfflineReviewPriority(root,tmp_path)
    cp=dict(X=cx,areas=np.full(len(x),60),offsets=np.arange(len(x)+1))
    result=model.predict(x,e,components=cp);baseline=old.predict(x,e)
    np.testing.assert_array_equal(result['estimated_iou'],baseline['estimated_iou'])
    np.testing.assert_allclose(result['ranking_score'],np.maximum(
        baseline['review_score']/.612,.75*gp.predict_mean(cx)[:,0]/.2),atol=1e-10,rtol=0)
    hidden_GT=model.predict(x,e,components=dict(cp,y=np.full(len(cx),np.nan),counts=np.full((len(x),9,3),-1)))
    np.testing.assert_array_equal(hidden_GT['ranking_score'],result['ranking_score'])
    for i in range(5):
        one=model.predict(x[i:i+1],e[i:i+1],components=dict(X=cx[i:i+1],areas=np.array([60]),offsets=np.array([0,1])))
        np.testing.assert_allclose(one['ranking_score'],result['ranking_score'][i:i+1],atol=1e-9,rtol=0)
    with pytest.raises(ValueError,match='unknown support-aware bundle'):SupportAwareReview(root)
    spec['candidate_use']='online_if_validated';(root/'bundle_manifest.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='cannot be an online'):OfflineReviewPriority(root,tmp_path)

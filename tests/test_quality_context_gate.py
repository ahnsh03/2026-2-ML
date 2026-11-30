import numpy as np
import pytest
from quality_estimation.quality_context_gate import fit_quality_context_gate, apply_quality_context_gate


def test_night_and_day_can_have_different_acceptable_predicted_iou():
    q = np.r_[np.linspace(.4, .6, 100), np.linspace(.8, .9, 100)]
    near = np.zeros(200);env = dict(environment_cluster=np.repeat([0, 1], 100),
        appearance_bin=np.repeat([0, 1], 100), environment_ood=np.zeros(200, bool))
    roads = np.tile(np.repeat(['a', 'b'], 50), 2)
    policy = fit_quality_context_gate(q, near, np.ones(200, bool), env, roads, shrinkage=0, near_override=False)
    assert policy['groups']['0']['predicted_IoU_cutoff'] < .5
    assert policy['groups']['1']['predicted_IoU_cutoff'] > .7
    out = apply_quality_context_gate(np.full(200, .55), np.full(200, .03), near,
                                     np.full(200, .03), env, policy)
    assert not out['review_candidate'][:100].any()
    assert out['review_candidate'][100:].all()


def test_zero_iou_ties_on_correct_empty_scenes_do_not_trigger():
    env = dict(environment_cluster=np.zeros(60, int), appearance_bin=np.zeros(60, int),
               environment_ood=np.zeros(60, bool))
    roads = np.repeat(['a', 'b'], 30);zero = np.zeros(60)
    policy = fit_quality_context_gate(zero, zero, np.ones(60, bool), env, roads)
    out = apply_quality_context_gate(zero, np.ones(60), zero, np.ones(60), env, policy)
    assert not out['review_candidate'].any()


def test_near_guard_can_request_review_when_whole_iou_looks_good():
    env = dict(environment_cluster=np.zeros(60, int), appearance_bin=np.zeros(60, int),
               environment_ood=np.zeros(60, bool))
    roads = np.repeat(['a', 'b'], 30)
    policy = fit_quality_context_gate(np.full(60, .8), np.full(60, .1),
        np.ones(60, bool), env, roads)
    out = apply_quality_context_gate(np.full(60, .95), np.full(60, .03),
        np.full(60, .9), np.full(60, .03), env, policy)
    assert out['review_candidate'].all()


def test_common_IoU_reference_cannot_have_a_hidden_non_OOD_subgroup():
    q=np.linspace(.1,.9,160);near=np.linspace(0,1,160);normal=np.ones(160,bool)
    env=dict(environment_cluster=np.tile([0,1],80),appearance_bin=np.zeros(160,int),
             environment_ood=np.arange(160)<80)
    roads=np.tile(['a','b'],80)
    gate=fit_quality_context_gate(q,near,normal,env,roads,grouping='global',near_override=False)
    assert gate['groups']=={}
    applied=apply_quality_context_gate(q,np.ones(160)*.1,near,np.ones(160)*.1,env,gate)
    assert np.unique(applied['effective_predicted_IoU_cutoff']).size==1
    with pytest.raises(ValueError):
        fit_quality_context_gate(q,near,normal,env,np.full(160,'a'))

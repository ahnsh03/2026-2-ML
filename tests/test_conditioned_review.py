import numpy as np
import pytest
from quality_estimation.conditioned_review import fit_conditioned_gate, conditioned_review_score


def data():
    score = np.r_[np.linspace(.1, .3, 100), np.linspace(.5, .7, 100)]
    env = dict(environment_cluster=np.repeat([0, 1], 100),
               appearance_bin=np.repeat([0, 1], 100), environment_ood=np.zeros(200, bool))
    return score, env, np.tile(np.repeat(['road_a', 'road_b'], 50), 2)


def test_group_normalization_preserves_same_context_scale():
    score, env, roads = data()
    spec = fit_conditioned_gate(score, score, np.ones(200, bool), env, roads,
                                grouping='cluster', shrinkage=0)
    assert spec['groups']['0']['entry_score'] < spec['groups']['1']['entry_score']
    assert spec['groups']['0']['eligible']


def test_ood_and_unknown_context_fall_back_to_global():
    score, env, roads = data()
    spec = fit_conditioned_gate(score, score, np.ones(200, bool), env, roads,
                                grouping='cluster', shrinkage=0)
    env['environment_ood'][0] = True;env['environment_cluster'][1] = 999
    result = conditioned_review_score(score, score, env, spec)
    assert result['effective_entry_score'][0] == spec['global_entry_score']
    assert result['effective_entry_score'][1] == spec['global_entry_score']


def test_single_road_group_cannot_claim_conditional_calibration():
    score, env, roads = data()
    roads[:100] = 'road_a'
    spec = fit_conditioned_gate(score, score, np.ones(200, bool), env, roads, grouping='cluster')
    assert not spec['groups']['0']['eligible']
    assert spec['groups']['0']['entry_score'] == spec['global_entry_score']


def test_near_override_survives_a_lenient_context_threshold():
    score, env, roads = data()
    spec = fit_conditioned_gate(score, score, np.ones(200, bool), env, roads,
                                grouping='cluster', near_override=True)
    result = conditioned_review_score(np.zeros(200), np.full(200, spec['near_override_cutoff'] * 2), env, spec)
    assert (result['normalized_review_score'] >= 2).all()


def test_global_control_keeps_one_cutoff_even_when_ood_scores_are_high():
    score,env,roads=data();env['environment_ood'][100:]=True
    spec=fit_conditioned_gate(score,score,np.ones(200,bool),env,roads,grouping='global')
    applied=conditioned_review_score(score,score,env,spec)
    assert not spec['groups']
    assert (applied['effective_entry_score']==spec['global_entry_score']).all()
    assert not applied['used_group_reference'].any()


def test_common_normal_reference_cannot_be_fitted_on_only_one_road():
    score,env,roads=data();roads[:]='road_a'
    with pytest.raises(ValueError,match='separate calibration roads'):
        fit_conditioned_gate(score,score,np.ones(200,bool),env,roads,grouping='global')

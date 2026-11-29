import numpy as np
import pytest

from quality_estimation.environment_diversity import rf_diversity_select,nearest_representatives
from quality_estimation.support_review_selection import select_supported_review


def test_baseline_exactly_replays_existing_rf_priority_and_audit():
    ids=np.array([f'f{i:03}'for i in range(120)]);scores=np.linspace(0,1,120)
    got,_=rf_diversity_select(ids,scores,None,23,seed=8)
    reference=select_supported_review(ids,scores,np.zeros(120),np.zeros(120,int),23,seed=8)[0]
    np.testing.assert_array_equal(got,reference)


def test_diversity_only_uses_rf_candidates_and_can_add_underrepresented_cluster():
    ids=np.array([f'f{i:03}'for i in range(100)]);scores=np.arange(100)[::-1].astype(float)
    groups=np.zeros(100,int);groups[15:25]=1;groups[60:]=2
    selected,details=rf_diversity_select(ids,scores,groups,20,seed=9)
    assert len(selected)==len(set(selected))==20
    assert details['rf_priority_slots']==15
    assert details['diversity_slots']==3
    assert details['audit_slots']==2
    assert 1 in groups[selected[:18]]
    assert 2 not in groups[selected[:18]]
    assert set(selected[:18])<=set(details['candidate_pool'])


def test_cluster_renumbering_and_input_row_order_do_not_change_priority_choices():
    ids=np.array([f'f{i:03}'for i in range(100)]);scores=np.arange(100)[::-1].astype(float)
    groups=np.arange(100)%4
    a,_=rf_diversity_select(ids,scores,groups,20,audit_fraction=0)
    b,_=rf_diversity_select(ids,scores,17-groups,20,audit_fraction=0)
    np.testing.assert_array_equal(a,b)
    perm=np.random.default_rng(3).permutation(100)
    c,_=rf_diversity_select(ids[perm],scores[perm],groups[perm],20,audit_fraction=0)
    np.testing.assert_array_equal(ids[a],ids[perm][c])


def test_small_and_empty_budgets_and_invalid_samples():
    for budget in [0,1,3]:
        selected,_=rf_diversity_select(np.array(['c','b','a']),np.array([1,1,1]),np.array([0,0,1]),budget)
        assert len(set(selected))==budget
    with pytest.raises(ValueError):rf_diversity_select(['a','a'],[1,2],[0,1],1)
    with pytest.raises(ValueError):rf_diversity_select(['a'],[np.nan],[0],1)


def test_representatives_are_nearest_with_id_tie_break_and_empty_clusters():
    ids=np.array(['b','a','c']);labels=np.array([0,0,1])
    distances=np.array([[1.,3.,4.],[1.,3.,4.],[4.,.5,4.]])
    result=nearest_representatives(ids,labels,distances,k=3,count=3)
    assert result=={'0':[1,0],'1':[2],'2':[]}

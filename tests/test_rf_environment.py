import numpy as np
import pytest

from quality_estimation.rf_environment import align_histograms,photo12,cluster_features,balanced_brier


def test_context_alignment_uses_ids_not_pack_order():
    result=align_histograms(['b','a'],['a','extra','b'],np.array([[1,2],[9,9],[3,4]]))
    np.testing.assert_array_equal(result,[[3,4],[1,2]])
    with pytest.raises(ValueError,match='duplicate'):
        align_histograms(['a'],['a','a'],[[1],[2]])
    with pytest.raises(ValueError,match='missing'):
        align_histograms(['missing'],['a'],[[1]])


def test_cluster_ids_are_onehot_and_all_distances_are_exposed():
    embedding=np.array([[0.,99.,0.],[3.,99.,4.]])
    centers=np.array([[0.,0.],[3.,4.]])
    features,labels=cluster_features(embedding,centers,np.array([0,2]))
    np.testing.assert_array_equal(labels,[0,1])
    np.testing.assert_allclose(features,[[1,0,0,5],[0,1,5,0]])
    changed=cluster_features(embedding,centers[::-1],np.array([0,2]))[0]
    np.testing.assert_allclose(changed,features[:,[1,0,3,2]])


def test_photo12_evaluation_keeps_training_normalization():
    weather=np.tile([1,0,0,0,0,0],(2,1));presence=np.tile([0,1],(2,1))
    result=photo12(weather,presence,np.array([[10.,20.,30.,40.],[100.,200.,300.,400.]]),
                   np.array([10.,20.,30.,40.]),np.ones(4))
    np.testing.assert_array_equal(result[0,-4:],np.zeros(4))
    np.testing.assert_array_equal(result[1,-4:],np.full(4,.75))
    np.testing.assert_array_equal(result[:,:8],np.tile([1,0,0,0,0,0,0,1],(2,1)))


def test_balanced_brier_is_not_majority_class_dominated():
    truth=np.array([[0,0,0]]*9+[[1,1,1]])
    assert balanced_brier(truth,np.zeros_like(truth))==.5
    assert balanced_brier(truth,truth)==0

import numpy as np
from quality_estimation import coherent_visibility as c
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.review_target_registry import normal_mask,targets_for_pack,target_definition


def test_coherence_retains_local_clear_paint_without_extending_into_dark_bands():
    gt=np.zeros((360,640),bool);gt[200:240,200:204]=True
    seed=np.zeros_like(gt);seed[208:216,200:204]=True
    result=c.retained_GT(gt,seed,16)
    assert result[208:224,200:204].all()
    assert not result[224:240].any()
    assert not np.any(result&~gt)and not np.any(seed&~result)


def test_precision_keeps_non_GT_hallucinations_even_when_no_GT_is_visible():
    profile=SpatialProfile.load();regions=profile.native[::2,::2]
    gt=np.zeros((360,640),bool);gt[250:260,180:184]=True
    prediction=gt.copy();prediction[260:270,280:290]=True
    stats=c.statistics(prediction,gt,np.zeros_like(gt),regions)
    from quality_estimation.tolerant_review import tolerant_statistics
    full=tolerant_statistics(prediction,gt,regions,1)
    np.testing.assert_array_equal(stats[:,2:],full[:,2:])
    assert stats[:,0].sum()==0 and stats[:,2].sum()-stats[:,3].sum()>0


def test_unknown_FN_is_not_invented_as_a_normal_or_negative_training_target():
    full=np.zeros((5,9,4),int);visible=np.zeros_like(full)
    full[:,6]=[[80,0,0,0],[0,0,60,0],[80,0,60,0],[80,70,60,60],[0,0,0,0]]
    visible[:]=full;visible[:,6,:2]=[[0,0],[0,0],[40,0],[60,60],[0,0]]
    target=c.targets(visible,full)
    np.testing.assert_array_equal(target['training_eligible'],[False,True,True,True,True])
    np.testing.assert_array_equal(normal_mask(target),[False,False,False,True,True])
    np.testing.assert_array_equal(target['near']['false_positive'],[False,True,True,False,False])
    np.testing.assert_array_equal(target['whole_gt_pixels'],[80,0,80,80,0])
    pack=dict(stats_r1=full,stats_coherent_contrast02_band16_r1=visible)
    assert targets_for_pack(pack,'coherent_contrast02_band16_r1')['training_eligible'][0]==False
    assert target_definition('coherent_contrast02_band16_r1')['mask_inputs'].endswith('no perception output')
    from quality_estimation.component_review import FN_targets
    # A known hallucination establishes the union event but cannot create a
    # negative FN training label when FN visibility support is unknown.
    fn=FN_targets(pack)
    np.testing.assert_array_equal(fn['training_eligible'],[False,True,False,True,True])


def test_unknown_requests_are_reported_without_inflating_normal_denominators():
    from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import review_metrics
    target=dict(error_targets=np.zeros((3,3)),normal_eligible=np.array([False,True,True]),
        near=dict(false_negative=np.zeros(3,bool),false_positive=np.zeros(3,bool)),
        whole_gt_pixels=np.array([80,80,80]))
    data=dict(hour=np.array([21,21,13]),site=np.array(['a','a','b']))
    metrics=review_metrics(np.ones(3,bool),data,target)
    assert metrics['overall']['review_normals']==2
    assert metrics['night']['review_normals']==1
    assert metrics['night']['review_unknowns']==1
    assert metrics['night']['selected_unknowns']==1

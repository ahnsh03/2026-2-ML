import numpy as np
import pytest
from quality_estimation.compact_iou_policy import fit_iou_reference,apply_iou_policy


def case():
    env=dict(environment_cluster=np.repeat([0,1,2],80),appearance_bin=np.repeat([0,1,2],80),
             environment_ood=np.zeros(240,bool))
    q=np.r_[np.linspace(.4,.65,80),np.linspace(.6,.8,80),np.linspace(.8,.95,80)]
    roads=np.tile(np.repeat(['road_a','road_b'],40),3)
    return q,np.ones(240,bool),np.full(240,200),env,roads


def test_supported_dark_reference_is_lower_without_dropping_GP_guard():
    q,normal,gt,env,roads=case()
    p=fit_iou_reference(q,normal,gt,env,roads,shrinkage=0)
    assert p['groups']['0']['predicted_IoU_cutoff']<.5
    assert p['groups']['2']['predicted_IoU_cutoff']>.8
    out=apply_iou_policy(np.full(240,.6),np.zeros(240),np.ones(240),env,p)
    assert not out['review_candidate'][:80].any()
    assert out['review_candidate'][160:].all()
    guarded=apply_iou_policy(np.full(240,.99),np.full(240,.9),np.zeros(240),env,p)
    assert guarded['GP_guard_request'].all()
    assert guarded['review_candidate'].all()


def test_quality_only_ablation_cannot_trigger_from_a_diagnostic_error_head():
    q,normal,gt,env,roads=case()
    p=fit_iou_reference(q,normal,gt,env,roads,shrinkage=0)
    p['guard_kind']='none'
    good=apply_iou_policy(np.full(240,.99),np.full(240,999.),np.ones(240),env,p)
    assert not good['review_candidate'].any()
    assert not good['GP_guard_request'].any()
    low=apply_iou_policy(np.zeros(240),np.full(240,-999.),np.ones(240),env,p)
    assert low['quality_gate_request'].all()
    assert low['review_candidate'].all()


def test_low_support_and_unknown_frames_cannot_collapse_IoU_reference():
    q,normal,gt,env,roads=case()
    normal[:80]=False;gt[80:160]=0;q[:160]=0
    p=fit_iou_reference(q,normal,gt,env,roads,shrinkage=0)
    assert p['reference_rows']==80
    assert p['common_predicted_IoU_cutoff']>.8
    assert not p['groups']['0']['eligible']
    assert not p['groups']['1']['eligible']


def test_unsupported_or_OOD_context_uses_common_reference():
    q,normal,gt,env,roads=case();roads[:80]='same_road'
    p=fit_iou_reference(q,normal,gt,env,roads,shrinkage=0)
    assert not p['groups']['0']['eligible']
    env['environment_ood'][160:]=True
    out=apply_iou_policy(q,np.zeros(240),np.ones(240),env,p)
    assert np.all(out['effective_predicted_IoU_cutoff'][:80]==p['common_predicted_IoU_cutoff'])
    assert np.all(out['effective_predicted_IoU_cutoff'][160:]==p['common_predicted_IoU_cutoff'])
    assert not out['used_group_reference'][160:].any()


def test_NN_support_filter_never_disables_the_GP_guard():
    q,normal,gt,env,roads=case()
    p=fit_iou_reference(q,normal,gt,env,roads,minimum_predicted_fraction=50/(320*180))
    out=apply_iou_policy(np.zeros(240),np.linspace(0,1,240),np.zeros(240),env,p)
    assert not out['quality_gate_request'].any()
    assert np.array_equal(out['review_candidate'],np.linspace(0,1,240)>=p['guard_cutoff'])


def test_linear_reference_and_OOD_fallback_share_runtime_rule():
    q,normal,gt,env,roads=case();p=fit_iou_reference(q,normal,gt,env,roads)
    p.update(kind='linear_reference',grouping='global',descriptor_mean=[0,0],
             descriptor_scale=[1,1],coefficients=[.2,0],intercept=.4)
    env['compact_descriptors']=np.repeat([[0,0],[1,0],[2,0]],80,axis=0)
    env['environment_ood'][-1]=True
    out=apply_iou_policy(np.full(240,.65),np.zeros(240),np.ones(240),env,p)
    assert np.allclose(out['effective_predicted_IoU_cutoff'][[0,80,160]],[.4,.6,.8])
    assert out['effective_predicted_IoU_cutoff'][-1]==p['common_predicted_IoU_cutoff']


def test_one_road_or_nonfinite_reference_is_rejected():
    q,normal,gt,env,roads=case()
    with pytest.raises(ValueError):fit_iou_reference(q,normal,gt,env,np.full(240,'a'))
    q[0]=np.nan
    with pytest.raises(ValueError):fit_iou_reference(q,normal,gt,env,roads)


def test_separate_near_offroad_guard_does_not_declare_far_only_failure():
    q,normal,gt,env,roads=case();p=fit_iou_reference(q,normal,gt,env,roads)
    p.update(guard_kind='separate_near_offroad',near_guard_cutoff=.6,offroad_guard_cutoff=.4)
    error=np.tile([.1,.99,.1],(240,1));error[1,0]=.8;error[2,2]=.7
    out=apply_iou_policy(np.full(240,.99),np.ones(240),np.ones(240),env,p,error_scores=error)
    assert not out['review_candidate'][0]
    assert out['GP_guard_request'][1:3].all()
    with pytest.raises(ValueError):apply_iou_policy(q,np.ones(240),np.ones(240),env,p)


def test_near_marked_reference_and_online_proxy_have_distinct_GT_boundaries():
    q,normal,gt,env,roads=case();near=np.full(240,100.);near[:80]=0
    p=fit_iou_reference(q,normal,gt,env,roads,visible_near_support=near,
        minimum_visible_near_support=50)
    assert p['reference_rows']==160
    assert not p['groups']['0']['eligible']
    p.update(support_mode='near_pixels',minimum_predicted_near_pixels=12.5)
    # There is no GT argument to application. A near FN with no NN paint can
    # still enter through the independent GP guard.
    out=apply_iou_policy(np.zeros(240),np.r_[1.,np.zeros(239)],np.ones(240),env,p,
        predicted_near_pixels=np.zeros(240))
    assert not out['quality_gate_request'].any()
    assert out['GP_guard_request'][0]
    assert out['review_candidate'].sum()==1


def test_IoU_can_require_moderate_GP_evidence_without_disabling_severe_guard():
    q,normal,gt,env,roads=case();p=fit_iou_reference(q,normal,gt,env,roads)
    p.update(guard_kind='separate_near_offroad',near_guard_cutoff=.7,offroad_guard_cutoff=.4,
        require_GP_corroboration=True,moderate_near_cutoff=.4,moderate_offroad_cutoff=.2)
    error=np.tile([.1,.99,.1],(240,1));error[1,0]=.5;error[2,0]=.8;error[3,0]=.5
    quality=np.full(240,.1);quality[2:4]=.99
    out=apply_iou_policy(quality,np.ones(240),np.ones(240),env,p,error_scores=error)
    assert out['quality_below_cutoff'][0]
    assert not out['review_candidate'][0]
    assert out['quality_gate_request'][1]and out['review_candidate'][1]
    assert out['GP_guard_request'][2]and out['review_candidate'][2]
    assert not out['review_candidate'][3]
    assert out['review_request_basis'][1]=='corroborated_IoU'

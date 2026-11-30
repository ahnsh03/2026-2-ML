"""RGB-conditioned estimated-IoU floors with an independent frozen GP guard.

The floor is an empirical lower reference of predicted quality on offline
Cal-normal, GT-supported scenes. It is not a guarantee of normality, a new IoU
definition, or a probability. Online application receives no GT or clock tags.
The explicit quality-only ablation disables the error guard; error retention
then requires independent measurement rather than an OR-guard argument.
"""
import math
import numpy as np


VERSION='compact-environment-IoU-policy-1'
MIN_REFERENCE=20


def lower_reference(values,rate):
    values=np.asarray(values,float)
    if (values.ndim!=1 or len(values)<MIN_REFERENCE or not np.isfinite(values).all()
            or not 0<rate<1 or (values<0).any()or(values>1).any()):
        raise ValueError('at least20 bounded Cal-normal quality references required')
    rank=max(1,min(len(values),math.floor((len(values)+1)*rate)))
    return max(0.,float(np.nextafter(np.sort(values)[rank-1],-np.inf))-1e-10)


def context_ids(environment,grouping):
    if grouping=='global':return np.zeros(len(environment['environment_cluster']),int)
    if grouping not in ['cluster','appearance']:
        raise ValueError('small cluster/appearance or one global reference required')
    return np.asarray(environment['environment_cluster'if grouping=='cluster'else'appearance_bin'])


def fit_iou_reference(quality,normal,gt_support,environment,roads,*,grouping='cluster',
                      rate=.1,shrinkage=30.,minimum_GT_support=100,
                      minimum_predicted_fraction=0.,guard_cutoff=.612,
                      visible_near_support=None,minimum_visible_near_support=0.):
    """Fit only separate Cal references; unknowns must be absent from normal."""
    quality=np.asarray(quality,float);normal=np.asarray(normal,bool)
    gt_support=np.asarray(gt_support,float);roads=np.asarray(roads)
    groups=context_ids(environment,grouping);ood=np.asarray(environment['environment_ood'],bool)
    if (quality.ndim!=1 or any(v.shape!=quality.shape for v in [normal,gt_support,roads,groups,ood])
            or not np.isfinite(quality).all()or not np.isfinite(gt_support).all()
            or(gt_support<0).any()or not math.isfinite(shrinkage)or shrinkage<0
            or not 0<=minimum_predicted_fraction<=1 or minimum_GT_support<=0
            or not math.isfinite(guard_cutoff)or guard_cutoff<=0):
        raise ValueError('invalid separate Cal reference arrays/settings')
    reference=normal&(gt_support>=minimum_GT_support)
    if minimum_visible_near_support:
        near=np.asarray(visible_near_support,float)
        if near.shape!=quality.shape or not np.isfinite(near).all()or(near<0).any()or minimum_visible_near_support<0:
            raise ValueError('aligned finite retained-near GT support required for this Cal reference')
        reference&=near>=minimum_visible_near_support
    if reference.sum()<30 or len(np.unique(roads[reference]))<2:
        raise ValueError('supported Cal normals on at least two roads required')
    common=lower_reference(quality[reference],rate)
    references={}
    for group in ([]if grouping=='global'else np.unique(groups)):
        take=reference&(groups==group)&~ood
        n=int(take.sum());nr=int(len(np.unique(roads[take])))
        eligible=n>=MIN_REFERENCE and nr>=2
        local=lower_reference(quality[take],rate)if eligible else None
        weight=n/(n+shrinkage)if eligible else 0.
        references[str(group)]=dict(normal_reference_rows=n,roads=nr,eligible=eligible,
            local_cutoff=local,shrinkage_weight=weight,
            predicted_IoU_cutoff=(1-weight)*common+weight*local if eligible else common)
    return dict(version=VERSION,kind='group_reference',grouping=grouping,groups=references,
        common_predicted_IoU_cutoff=common,normal_tail_rate=rate,shrinkage=shrinkage,
        reference_rows=int(reference.sum()),minimum_GT_support=minimum_GT_support,
        minimum_visible_near_GT_support=minimum_visible_near_support,
        minimum_predicted_fraction=minimum_predicted_fraction,guard_cutoff=float(guard_cutoff),
        quality_margin_scale=.1,guard_margin_scale=.1,
        quality_strict_comparison_margin=1e-9,
        interpretation='Cal-normal predicted-IoU reference; not raw-GT required IoU or a probability',
        scope='Offline GT support defines the fitting reference only. Online gates use predicted quality, RGB appearance and NN support; the deployed GP utility guard remains active.')


def effective_cutoff(environment,spec):
    groups=context_ids(environment,spec['grouping'])
    ood=np.asarray(environment['environment_ood'],bool)
    common=float(spec['common_predicted_IoU_cutoff'])
    if spec['kind']=='group_reference':
        records=[spec['groups'].get(str(g),{})for g in groups]
        used=np.array([r.get('eligible',False)for r in records],bool)&~ood
        cut=np.array([r.get('predicted_IoU_cutoff',common)for r in records],float)
    elif spec['kind']=='linear_reference':
        values=np.asarray(environment['compact_descriptors'],float)
        mean,scale,coef=[np.asarray(spec[k],float)for k in ['descriptor_mean','descriptor_scale','coefficients']]
        if (values.ndim!=2 or values.shape[0]!=len(groups)or mean.shape!=scale.shape
                or coef.shape!=mean.shape or values.shape[1]!=len(coef)
                or not all(np.isfinite(v).all()for v in [values,mean,scale,coef])or(scale<=0).any()):
            raise ValueError('linear reference descriptor meaning/dimensions differ')
        cut=np.clip(float(spec['intercept'])+np.clip((values-mean)/scale,-4,4)@coef,0,1)
        used=~ood
    else:raise ValueError('unknown compact IoU reference kind')
    cut[ood]=common
    if cut.shape!=ood.shape or not np.isfinite(cut).all()or(cut<0).any()or(cut>1).any():
        raise ValueError('finite bounded appearance IoU cutoffs required')
    return cut,used


def apply_iou_policy(quality,utility,predicted_lane_fraction,environment,spec,*,error_scores=None,predicted_near_pixels=None):
    if spec.get('version')!=VERSION:raise ValueError('unknown compact IoU policy')
    quality,utility,fraction=[np.asarray(v,float)for v in [quality,utility,predicted_lane_fraction]]
    if (quality.ndim!=1 or any(v.shape!=quality.shape for v in [utility,fraction])
            or not all(np.isfinite(v).all()for v in [quality,utility,fraction])
            or(quality<0).any()or(quality>1).any()or(fraction<0).any()or(fraction>1).any()):
        raise ValueError('bounded quality/support and finite GP utility required')
    cut,used=effective_cutoff(environment,spec)
    if cut.shape!=quality.shape:raise ValueError('IoU context population differs')
    active=(cut>0)&(fraction>=spec['minimum_predicted_fraction'])
    support_mode=spec.get('support_mode','global_fraction')
    if support_mode=='near_pixels':
        near=np.asarray(predicted_near_pixels,float)
        minimum=float(spec['minimum_predicted_near_pixels'])
        if near.shape!=quality.shape or not np.isfinite(near).all()or(near<0).any()or not math.isfinite(minimum)or minimum<=0:
            raise ValueError('finite existing-NN near paint support required')
        active&=near>=minimum
    elif support_mode!='global_fraction':raise ValueError('unknown NN quality-gate support rule')
    qscale,gscale=float(spec['quality_margin_scale']),float(spec['guard_margin_scale'])
    eps=float(spec['quality_strict_comparison_margin']);guard=float(spec['guard_cutoff'])
    if min(qscale,gscale,eps,guard)<=0 or not np.isfinite([qscale,gscale,eps,guard]).all():
        raise ValueError('positive finite frozen score scales required')
    qmargin=np.where(active,(cut-quality)/qscale-eps,-1e6)
    below_quality_cut=active&(qmargin>=0)
    guard_kind=spec.get('guard_kind','utility')
    if guard_kind=='none':
        gmargin=np.full(len(quality),-1e6)
    elif guard_kind=='utility':
        gmargin=(utility-guard)/gscale
    elif guard_kind=='separate_near_offroad':
        error=np.asarray(error_scores,float)
        cuts=np.asarray([spec['near_guard_cutoff'],spec['offroad_guard_cutoff']],float)
        if error.shape!=(len(quality),3)or not np.isfinite(error).all()or not np.isfinite(cuts).all()or(cuts<=0).any():
            raise ValueError('separate guards require three raw GP task means and positive head cutoffs')
        gmargin=np.maximum((error[:,0]-cuts[0])/gscale,(error[:,2]-cuts[1])/gscale)
    else:raise ValueError('unknown GP guard kind')
    corroboration=np.zeros(len(quality),bool)
    if spec.get('require_GP_corroboration',False):
        if guard_kind!='separate_near_offroad':raise ValueError('corroboration requires explicit near/offroad guard heads')
        low=np.asarray([spec['moderate_near_cutoff'],spec['moderate_offroad_cutoff']],float)
        if not np.isfinite(low).all()or(low<=0).any()or(low>cuts).any():
            raise ValueError('positive moderate GP thresholds must not exceed severe guard thresholds')
        moderate=np.maximum((error[:,0]-low[0])/gscale,(error[:,2]-low[1])/gscale)
        corroboration=moderate>=0
        qmargin=np.minimum(qmargin,moderate)
    score=1+np.maximum(qmargin,gmargin)
    quality_request=active&(qmargin>=0);guard_request=gmargin>=0
    return dict(review_rank_score=score,review_candidate=score>=1,
        effective_predicted_IoU_cutoff=cut,used_group_reference=used,
        quality_gate_supported=active,quality_gate_request=quality_request,
        quality_below_cutoff=below_quality_cut,GP_corroboration_request=corroboration,
        GP_guard_request=guard_request,
        review_request_basis=np.where(quality_request&guard_request,'IoU_and_GP_guard',
            np.where(quality_request,'corroborated_IoU'if spec.get('require_GP_corroboration')else'conditional_IoU',
                     np.where(guard_request,'GP_guard','below_gate'))))

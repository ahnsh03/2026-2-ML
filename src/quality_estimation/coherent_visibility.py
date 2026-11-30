"""Offline coherent RGB/GT contrast proxy and explicit unknown FN support.

No prediction enters the retained-GT mask. Precision always uses all GT and
all predictions. This proxy does not certify physical or human visibility.
"""
import cv2
import numpy as np
from .visibility_targets import visibility_definition
from .tolerant_review import tolerant_statistics, tolerant_targets


def definition(band=16,target_mode='binary_events'):
    if band not in [16,32]or target_mode not in ['binary_events','continuous_severity']:
        raise ValueError('bounded coherent-visibility recipe required')
    return dict(version='coherent-visibility-review-target-1',
        recipe='coherent_contrast02_band'+str(band)+'_r1',
        profile='roi9-front-v1',count_grid_hw=[360,640],
        contrast_seed=visibility_definition(.02),row_band_pixels=band,
        connectivity=8,minimum_seed_pixels=2,minimum_seed_fraction=.2,
        preserve_original_seed=True,radius=1,support_pixels=50,
        correct_fraction=.8,target_mode=target_mode,
        error_target_names=(['near_coherent_visible_error','far_coherent_visible_error','offroad_tolerant_fp']
            if target_mode=='binary_events'else
            ['near_coherent_visible_deficit','far_coherent_visible_deficit','offroad_tolerant_fp_deficit']),
        near_unknown='full nearGT>=50 and retained nearGT<50 and no known nearFP; excluded from joint fitting and normal reference',
        precision='all GT and all predictions retained; identical radius1 FP labels',
        mask_inputs='RGB/GT contrast seeds and GT only; no perception output',
        whole_frame_target='unchanged raw white+yellow IoU',
        scope='Photometric-coherence engineering proxy, not physical visibility truth or safety normality')


def retained_GT(gt,seed,band=16):
    gt,seed=np.asarray(gt),np.asarray(seed)
    if (gt.dtype!=np.bool_ or seed.dtype!=np.bool_ or gt.shape!=(360,640)
            or seed.shape!=gt.shape or np.any(seed&~gt)or band not in [16,32]):
        raise ValueError('aligned GT and subset contrast seed required')
    out=seed.copy()
    for start in range(0,360,band):
        stop=min(start+band,360)
        n,labels,stats,_=cv2.connectedComponentsWithStats(gt[start:stop].astype(np.uint8),connectivity=8)
        area=stats[:,cv2.CC_STAT_AREA]
        count=np.bincount(labels[seed[start:stop]],minlength=n)
        keep=(count>=2)&(count>=.2*area);keep[0]=False
        out[start:stop]|=keep[labels]
    return out


def statistics(prediction,gt,seed,regions,band=16):
    visible=retained_GT(gt,seed,band)
    full=tolerant_statistics(prediction,gt,regions,1)
    matched=cv2.dilate(np.asarray(prediction,np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    result=full.copy()
    result[:,0]=np.bincount(regions[visible],minlength=9)
    result[:,1]=np.bincount(regions[visible&matched],minlength=9)
    return result


def targets(visible_statistics,full_statistics):
    full=np.asarray(full_statistics);visible=np.asarray(visible_statistics)
    if visible.shape!=full.shape or visible.ndim!=3 or visible.shape[1:]!=(9,4):
        raise ValueError('paired full/retained radius1 statistics required')
    if (not np.array_equal(visible[:,:,2:],full[:,:,2:])
            or(visible[:,:,:2]>full[:,:,:2]).any()):
        raise ValueError('visibility cannot change precision or add GT support')
    result=tolerant_targets(visible)
    original=tolerant_targets(full)
    known=(original['near']['gt_pixels']<50)|(result['near']['gt_pixels']>=50)
    # A definite near FP establishes the near union event even when FN support
    # is unknown. Otherwise do not invent a negative near training label.
    eligible=known|result['near']['false_positive']
    result.update(training_eligible=eligible,normal_eligible=known,
        near_FN_known=known,whole_gt_pixels=original['whole_gt_pixels'],
        retained_gt_pixels=visible[:,:,0].sum(1),
        full_near_GT_pixels=original['near']['gt_pixels'])
    return result

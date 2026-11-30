"""GT-free near-component descriptors and exact GP pixel-weighted aggregation.

This adapts the component-oriented meta-quality idea. Its labels are unmatched
prediction fractions, not the original MetaSeg component-IoU classifier.
"""
from dataclasses import dataclass
import cv2
import numpy as np


FEATURES=(
    'log_area','bbox_width','bbox_height','centroid_x','centroid_y','bbox_fill',
    'boundary_fraction','horizontalness','anisotropy','radius_mean','radius_p90',
    'lane_probability_mean','stopline_probability_mean','binary_entropy_mean',
    'binary_entropy_boundary','four_class_entropy_mean','margin_mean',
    'gray_mean','gray_std','local_contrast_mean','bright_paint_fraction',
    'saturation_mean','blue_minus_red_mean','ambient_illumination',
    'frame_near_prediction_fraction','tiny_or_overflow_bucket',
)
GROUPS=('geometry',)*11+('confidence',)*6+('RGB',)*7+('geometry',)*2


@dataclass
class Components:
    X:np.ndarray
    areas:np.ndarray
    owner:np.ndarray


def extract_components(rgb,probability,profile,maximum_components=64):
    if (rgb.dtype!=np.uint8 or rgb.shape!=(720,1280,3)
            or probability.dtype!=np.float32 or probability.shape!=(4,360,640)
            or profile.version!='roi9-front-v1' or not 2<=maximum_components<=64
            or not np.isfinite(probability).all()or probability.min()<0
            or probability.max()>1 or not np.allclose(probability.sum(0),1,atol=2e-6,rtol=0)):
        raise ValueError('canonical RGB, normalized unpadded4class softmax and ROI9 required')
    region=profile.native[::2,::2];near=np.isin(region,[6,7])
    paint=np.isin(probability.argmax(0),(1,2))&near
    count,labels,stats,_=cv2.connectedComponentsWithStats(paint.astype(np.uint8),connectivity=8)
    if count==1:return Components(np.empty((0,len(FEATURES)),np.float32),np.empty(0,np.int64),np.full((360,640),-1,np.int32))
    candidates=np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=3)+1
    candidates=sorted(candidates.tolist(),key=lambda i:(-int(stats[i,cv2.CC_STAT_AREA]),i))
    keep=sorted(candidates[:maximum_components-1]);remainder=set(range(1,count))-set(keep)
    remap=np.full(count,-1,np.int32)
    for i,label in enumerate(keep):remap[label]=i
    if remainder:
        for label in remainder:remap[label]=len(keep)
    owner=remap[labels];n=len(keep)+bool(remainder)
    if not n:raise RuntimeError('predicted pixels lost during component grouping')
    thumb=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
    gray8=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY);gray=gray8.astype(np.float32)/255
    background=cv2.medianBlur(gray8,31).astype(np.float32)/255
    contrast=(gray-background)/np.maximum(gray+background,1/255)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_RGB2HSV);sat=hsv[:,:,1].astype(np.float32)/255
    bright=(gray-background>.02)&(contrast>.1)&((sat<.35)|((hsv[:,:,0]>=15)&(hsv[:,:,0]<=35)))
    lane=np.clip(probability[1]+probability[2],1e-7,1-1e-7)
    binary_entropy=-(lane*np.log(lane)+(1-lane)*np.log(1-lane))/np.log(2)
    entropy=-(probability*np.log(np.maximum(probability,1e-12))).sum(0)/np.log(4)
    top=np.partition(probability,2,axis=0)[2:];margin=top[1]-top[0]
    radius=cv2.distanceTransform(paint.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    ambient=.5*gray[region==8].mean()+.25*(gray[region==0].mean()+gray[region==1].mean())
    blue_red=(thumb[:,:,2].astype(np.float32)-thumb[:,:,0])/255
    fraction=float(paint.sum()/near.sum());values=[];areas=[]
    for i in range(n):
        mask=owner==i;y,x=np.where(mask);area=len(y);areas.append(area)
        w=int(x.max()-x.min()+1);h=int(y.max()-y.min()+1)
        vx=float(x.var());vy=float(y.var());xy=float(((x-x.mean())*(y-y.mean())).mean());total=vx+vy+1e-12
        interior=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8),
            borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        boundary=mask&~interior
        values.append([
            np.log1p(area)/np.log1p(near.sum()),w/640,h/360,x.mean()/639,y.mean()/359,
            area/(w*h),boundary.sum()/area,(vx-vy)/total,np.sqrt((vx-vy)**2+4*xy**2)/total,
            min(float(radius[mask].mean())/16,1),min(float(np.quantile(radius[mask],.9))/16,1),
            lane[mask].mean(),probability[3][mask].mean(),binary_entropy[mask].mean(),
            binary_entropy[boundary].mean(),entropy[mask].mean(),margin[mask].mean(),
            gray[mask].mean(),gray[mask].std(),contrast[mask].mean(),bright[mask].mean(),
            sat[mask].mean(),blue_red[mask].mean(),ambient,fraction,float(bool(remainder)and i==len(keep)),
        ])
    result=Components(np.asarray(values,np.float32),np.asarray(areas,np.int64),owner)
    if (result.X.shape!=(n,len(FEATURES))or not np.isfinite(result.X).all()
            or result.areas.sum()!=paint.sum()or np.any((owner>=0)!=paint)):
        raise RuntimeError('component features or predicted-pixel conservation failed')
    return result


def component_FP_targets(components,truth,radius=1):
    """Offline only: all GT is retained, including invisible paint."""
    if truth.dtype!=np.bool_ or truth.shape!=(360,640)or radius not in [0,1,2]:
        raise ValueError('aligned GT and bounded image-grid tolerance required')
    dilated=cv2.dilate(truth.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8)).astype(bool)
    hit=np.bincount(components.owner[dilated&(components.owner>=0)],minlength=len(components.areas))
    return 1-hit/np.maximum(components.areas,1),hit


def aggregate_component_GP(model,X,areas,*,uncertainty=False):
    areas=np.asarray(areas,float);X=np.asarray(X)
    if (X.ndim!=2 or len(X)!=len(areas)or len(X)>64 or not np.isfinite(areas).all()
            or(areas<=0).any()or len(model.y_mean_)!=1):
        raise ValueError('bounded component inputs/positive pixel weights and scalar GP required')
    if not len(areas):
        return dict(raw_FP_fraction_mean=0.,FP_fraction_mean=0.,paint_pixels=0,components=0,
                    supported=False,**({'FP_fraction_latent_sd':0.}if uncertainty else{}))
    weights=areas/areas.sum();mean=model.predict_mean(X)[:,0]
    raw=float(weights@mean)
    result=dict(raw_FP_fraction_mean=raw,FP_fraction_mean=float(np.clip(raw,0,1)),
        paint_pixels=int(areas.sum()),components=len(areas),supported=bool(areas.sum()>=50))
    if uncertainty:
        covariance=model.posterior_covariance(X,contrast=[1.])
        variance=float(weights@covariance@weights)
        if variance< -1e-9:raise ValueError('negative aggregate posterior variance')
        result['FP_fraction_latent_sd']=float(np.sqrt(max(variance,0)))
    return result

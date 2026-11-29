"""GT-free thickness/orientation summaries of frozen predicted lane pixels.

The near/far scopes are image bands, not metric distance or semantic roads.
These descriptors are inputs to a learned review model, never hard failure rules.
"""
import cv2
import numpy as np


STATISTICS=('radius_mean','radius_p90','horizontal_boundary_fraction','perspective_run_width_p90')
SCOPES=('near','far')


def ordered_features():
    return [scope+'.'+name for scope in SCOPES for name in STATISTICS]


def extract_lane_shape(prediction, profile):
    prediction=np.asarray(prediction)
    if prediction.dtype!=np.bool_ or prediction.shape!=(360,640) or profile.version!='roi9-front-v1':
        raise ValueError('hard640x360 lane mask and fixed ROI9 required')
    regions=profile.native[::2,::2]
    masks={scope:np.isin(regions,[profile.region_names.index(scope+'_'+side)
                                for side in ['left','right']]) for scope in SCOPES}
    horizon=int(np.where(masks['far'].any(1))[0][0])
    image=prediction.astype(np.uint8)
    radius=cv2.distanceTransform(image,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    gx=np.abs(cv2.Sobel(image.astype(np.float32),cv2.CV_32F,1,0))
    gy=np.abs(cv2.Sobel(image.astype(np.float32),cv2.CV_32F,0,1))
    values=[]
    for scope in SCOPES:
        mask=masks[scope];paint=prediction&mask
        radii=radius[paint]
        thickness=[min(float(radii.mean())/16,1),min(float(np.quantile(radii,.9))/16,1)] if len(radii) else [0.,0.]
        edge=float((gx[mask]+gy[mask]).sum(dtype=np.float64))
        horizontal=float(gy[mask].sum(dtype=np.float64)/edge) if edge else 0.
        widths=[]
        for y in np.flatnonzero(paint.any(1)):
            changes=np.diff(np.r_[False,paint[y],False].astype(np.int8))
            lengths=np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
            widths.extend(np.minimum(lengths/max(1,int(y)-horizon),1).tolist())
        width=float(np.quantile(widths,.9)) if widths else 0.
        values.extend([*thickness,horizontal,width])
    result=np.asarray(values,np.float32)
    if result.shape!=(8,)or not np.isfinite(result).all():raise ValueError('invalid lane shape vector')
    return result

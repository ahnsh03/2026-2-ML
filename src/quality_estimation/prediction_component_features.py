"""Near-band predicted-component geometry; descriptors, never failure labels."""
import cv2
import numpy as np


NAMES=('horizontal_component_fraction','vertical_component_fraction','tiny_component_fraction',
       'component_density','component_bbox_occupancy','five_row_concentration')


def ordered_features():
    return ['near.'+name for name in NAMES]


def extract_prediction_components(prediction,profile):
    if prediction.dtype!=np.bool_ or prediction.shape!=(360,640)or profile.version!='roi9-front-v1':
        raise ValueError('fixed ROI9 and hard640x360 lane prediction required')
    near=np.isin(profile.native[::2,::2],[6,7])
    mask=(prediction&near).astype(np.uint8);total=int(mask.sum())
    if not total:return np.zeros(6,np.float32)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if len(stats)<=1:return np.zeros(6,np.float32)
    w,h,area=stats[1:,cv2.CC_STAT_WIDTH],stats[1:,cv2.CC_STAT_HEIGHT],stats[1:,cv2.CC_STAT_AREA]
    horizontal=(w>=3*h)&(w>=6);vertical=(h>=2*w)&(h>=4)
    values=[area[horizontal].sum()/total,area[vertical].sum()/total,
        area[area<8].sum()/total,min(float((area>=3).sum())/max(total/1000,1)/20,1),
        np.sum(area*(area/(w*h)))/total,
        np.convolve(mask.sum(1),np.ones(5),mode='valid').max()/total]
    return np.asarray(values,np.float32)

"""RGB evidence at predicted near-lane pixels, without any GT input/removal.

Uncovered bright-paint candidates include crosswalks and other non-lane paint;
the learned model must resolve their context. They are not a second GT mask.
"""
import cv2
import numpy as np


NAMES=('predicted_gray_mean','predicted_local_contrast','predicted_paint_support',
       'predicted_saturation','predicted_dark_fraction','uncovered_bright_paint_fraction')


def ordered_features():
    return ['near.'+name for name in NAMES]


def extract_prediction_RGB(rgb,prediction,profile):
    if (rgb.dtype!=np.uint8 or rgb.shape!=(720,1280,3)or prediction.dtype!=np.bool_
            or prediction.shape!=(360,640)or profile.version!='roi9-front-v1'):
        raise ValueError('canonical front RGB, hard640x360 lane prediction and ROI9 required')
    thumb=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY)
    background=cv2.medianBlur(gray,31).astype(np.float32)/255
    intensity=gray.astype(np.float32)/255
    contrast=(intensity-background)/np.maximum(intensity+background,1/255)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_RGB2HSV)
    saturation=hsv[:,:,1].astype(np.float32)/255
    color=(saturation<.35)|((hsv[:,:,0]>=15)&(hsv[:,:,0]<=35))
    bright=(intensity-background>.02)&(contrast>.1)&color
    near=np.isin(profile.native[::2,::2],[6,7]);paint=prediction&near
    covered=cv2.dilate(prediction.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    missing=float((bright&~covered&near).sum()/near.sum())
    if paint.any():
        values=[intensity[paint].mean(),contrast[paint].mean(),bright[paint].mean(),
            saturation[paint].mean(),(gray[paint]<40).mean(),missing]
    else:values=[0.,0.,0.,0.,0.,missing]
    result=np.asarray(values,np.float32)
    if not np.isfinite(result).all():raise ValueError('nonfinite prediction/RGB agreement')
    return result

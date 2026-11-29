"""Explicit offline camera-encoding approximation; never edits source bytes."""
import cv2
import numpy as np


def input_transform(jpeg_quality=None):
    if jpeg_quality is None:return dict(kind='native')
    if type(jpeg_quality)is not int or not 1<=jpeg_quality<=100:
        raise ValueError('JPEG quality must be an integer from1 to100')
    return dict(kind='opencv_jpeg_roundtrip',quality=jpeg_quality)


def validate_source_reencoding(rows, jpeg_quality=None):
    """Received event JPEGs must be decoded once, without another JPEG roundtrip."""
    transform=input_transform(jpeg_quality)
    if transform['kind']=='native':return
    if any(row.get('offline_reencode_forbidden')is True
           or row.get('source_rgb_encoding')=='received_original_jpeg' for row in rows):
        raise ValueError('received original JPEG requires native decoding; disable the offline JPEG approximation')


def jpeg_roundtrip_rgb(rgb,quality=90):
    input_transform(quality)
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('uint8 RGB image required')
    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:raise ValueError('JPEG encoding failed')
    bgr=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape!=rgb.shape:raise ValueError('JPEG geometry changed')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

"""Train-only RGB context features for controlled RF error-head ablations."""
import numpy as np
from scipy.spatial.distance import cdist


def align_histograms(ids, histogram_ids, values):
    ids=np.asarray(ids);histogram_ids=np.asarray(histogram_ids);values=np.asarray(values)
    if len(set(ids.tolist()))!=len(ids) or len(set(histogram_ids.tolist()))!=len(histogram_ids):
        raise ValueError('duplicate context/sample IDs')
    if len(values)!=len(histogram_ids):
        raise ValueError('histogram row count differs')
    index={sid:i for i,sid in enumerate(histogram_ids.tolist())}
    if any(sid not in index for sid in ids.tolist()):
        raise ValueError('missing histogram sample')
    return values[[index[sid]for sid in ids.tolist()]]


def photo12(prob_weather, prob_presence, photo, mean, scale):
    weather=np.asarray(prob_weather);presence=np.asarray(prob_presence);photo=np.asarray(photo)
    if weather.shape!=(len(photo),6) or presence.shape!=(len(photo),2) or photo.shape!=(len(photo),4):
        raise ValueError('photo12 requires six weather/two presence/four photo columns')
    if np.any(np.asarray(scale)<=0):
        raise ValueError('invalid photo scale')
    result=np.c_[np.sqrt(np.maximum(np.c_[weather,presence],0)),
                 np.clip((photo-mean)/scale,-3,3)*.25].astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite context')
    return result


def cluster_features(embedding, centers, active):
    embedding=np.asarray(embedding);centers=np.asarray(centers);active=np.asarray(active)
    if centers.ndim!=2 or centers.shape[1]!=len(active):
        raise ValueError('center dimensions differ')
    distances=cdist(embedding[:,active],centers,'euclidean')
    labels=distances.argmin(1)
    onehot=np.eye(len(centers),dtype=np.float32)[labels]
    return np.c_[onehot,distances].astype(np.float32),labels


def balanced_brier(truth,predicted):
    truth=np.asarray(truth);predicted=np.asarray(predicted)
    losses=[]
    for j in range(3):
        parts=[float(np.mean((predicted[truth[:,j]==value,j]-value)**2))
               for value in [0,1] if np.any(truth[:,j]==value)]
        losses.append(float(np.mean(parts)))
    return float(np.dot(losses,[.6,.25,.15]))

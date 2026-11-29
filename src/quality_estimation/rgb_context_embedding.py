"""RGB context embeddings shared by offline clustering and online assignment."""
import numpy as np


def rgb_context_embedding(hist, photo, presence_probability, transforms, representation):
    hist, photo, presence = [np.asarray(x, float) for x in (hist, photo, presence_probability)]
    if hist.ndim != 2 or photo.shape != (len(hist), 4) or presence.shape != (len(hist), 2):
        raise ValueError('RGB context dimensions differ')
    if not all(np.isfinite(x).all() for x in (hist, photo, presence)):
        raise ValueError('RGB context values must be finite')
    if representation not in ['photometric_pca8', 'photometric_presence_pca10']:
        raise ValueError('unknown RGB context embedding')
    t = transforms
    scaled = (hist - t['hist_mean']) / t['hist_scale']
    pca = ((scaled - t['pca_mean']) @ t['pca_components'][:4].T) / np.sqrt(t['pca_variance'][:4])
    if pca.shape[1] != 4:
        raise ValueError('four fitted RGB PCA coordinates required')
    light = np.clip((photo - t['photo_mean']) / t['photo_scale'], -3, 3)
    values = [pca * .5, light]
    if representation == 'photometric_presence_pca10':
        values.append(np.sqrt(np.maximum(presence, 0)) * .5)
    result = np.column_stack(values)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite RGB context embedding')
    return result

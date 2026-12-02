"""Feature-only admission orders for a version-specific data-efficiency study.

Simulator tags and GT targets are deliberately absent from this interface.
All budgets are prefixes of one frozen order, so budget comparisons do not
silently replace samples. Appearance quotas use previously fitted groups.
"""
from collections import deque
import numpy as np


def balanced_order(ids, groups, *, priority=None, seed=0):
    ids, groups = np.asarray(ids), np.asarray(groups)
    if ids.ndim != 1 or groups.shape != ids.shape or len(set(ids)) != len(ids):
        raise ValueError('unique one-dimensional IDs and aligned appearance groups required')
    if priority is not None:
        priority = np.asarray(priority, float)
        if priority.shape != ids.shape or not np.isfinite(priority).all():
            raise ValueError('finite aligned priorities required')
    rng = np.random.default_rng(seed)
    bins = {}
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group).tolist()
        order = (rng.permutation(indices).tolist() if priority is None else
                 sorted(indices, key=lambda i: (-priority[i], str(ids[i]))))
        bins[group] = deque(order)
    counts = {g: 0 for g in bins}
    output = []
    while any(bins.values()):
        group = min((g for g in bins if bins[g]), key=lambda g: (counts[g], g))
        output.append(bins[group].popleft())
        counts[group] += 1
    return np.asarray(output, dtype=int)


def admission_orders(ids, estimated_iou, appearance_groups, *, seed):
    ids = np.asarray(ids)
    quality = np.asarray(estimated_iou, float)
    groups = np.asarray(appearance_groups)
    if (ids.ndim != 1 or quality.shape != ids.shape or groups.shape != ids.shape
            or len(set(ids)) != len(ids) or not len(ids) or not np.isfinite(quality).all()
            or (quality < 0).any() or (quality > 1).any()):
        raise ValueError('unique IDs, bounded GP predictions and aligned RGB groups required')
    priority = 1.0 - quality
    return dict(
        UniformRandom=np.random.default_rng(seed).permutation(len(ids)),
        GPQuality=np.asarray(sorted(range(len(ids)), key=lambda i: (-priority[i], str(ids[i])))),
        RGBBalancedRandom=balanced_order(ids, groups, seed=seed),
        GPBalanced=balanced_order(ids, groups, priority=priority, seed=seed))

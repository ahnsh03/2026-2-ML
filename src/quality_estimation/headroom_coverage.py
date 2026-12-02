"""Conservative GP headroom and feature coverage for offline label admission.

Reference levels must come from an already labelled fitting set, not candidate
GT. They describe observed quality in RGB groups, not human visibility or a
physical failure threshold. Coverage is a heuristic in frozen GP input space;
it is not posterior conditional information gain.
"""
import numpy as np


def group_reference(quality, groups, *, quantile=.9, minimum_count=30):
    quality, groups = np.asarray(quality, float), np.asarray(groups)
    if (quality.ndim != 1 or not len(quality) or groups.shape != quality.shape
            or not np.isfinite(quality).all() or (quality < 0).any()
            or (quality > 1).any() or not 0 < quantile < 1 or minimum_count < 1):
        raise ValueError('bounded fitting quality and aligned group membership required')
    fallback = float(np.quantile(quality, quantile))
    return {int(g): float(np.quantile(quality[groups == g], quantile))
            if (groups == g).sum() >= minimum_count else fallback
            for g in sorted(set(groups.tolist()))}, fallback


def headroom_coverage(ids, estimated_iou, epistemic_sd, references, features,
                      budget, *, prefilter_multiplier=4):
    """Select distinct quality opportunities; all input rows are GT-free.

    Subtract one epistemic SD from the estimated quality shortfall to avoid
    treating unsupported extrapolations as confident known errors. Shortlist
    the top4B shortfalls, then greedily cover standardized GP inputs with a
    bounded squared-distance novelty and a fixed headroom weight.
    """
    ids = np.asarray(ids)
    q, sd, ref = map(lambda a: np.asarray(a, float),
                     [estimated_iou, epistemic_sd, references])
    x = np.asarray(features, float)
    if (ids.ndim != 1 or not len(ids) or len(set(ids)) != len(ids)
            or any(a.shape != ids.shape for a in [q, sd, ref])
            or x.ndim != 2 or x.shape[0] != len(ids) or x.shape[1] < 1
            or not all(np.isfinite(a).all() for a in [q, sd, ref, x])
            or (q < 0).any() or (q > 1).any() or (sd < 0).any()
            or (ref < 0).any() or (ref > 1).any()
            or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(ids)
            or not isinstance(prefilter_multiplier, (int, np.integer))
            or prefilter_multiplier < 1):
        raise ValueError('unique aligned finite GT-free vectors and valid budget required')
    priority = ref - q - sd
    ranked = np.array(sorted(range(len(ids)), key=lambda i: (-priority[i], str(ids[i]))))
    candidate = ranked[:min(len(ids), int(prefilter_multiplier * budget))]
    candidate_x = x[candidate]
    p = priority[candidate]
    weight = .25 + .75 * (p - p.min()) / max(float(np.ptp(p)), 1e-12)
    minimum_distance = np.full(len(candidate), np.inf)
    available = np.ones(len(candidate), bool)
    selected = []
    at = 0
    for _ in range(budget):
        selected.append(int(candidate[at]))
        available[at] = False
        minimum_distance = np.minimum(minimum_distance,
                                      np.sum((candidate_x - candidate_x[at]) ** 2, axis=1))
        novelty = -np.expm1(-minimum_distance / (2 * x.shape[1]))
        score = weight * novelty
        score[~available] = -np.inf
        # candidate order already breaks exact ties by priority then ID.
        at = int(np.argmax(score))
    return np.asarray(selected, int), priority

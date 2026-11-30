"""Cal-normal predicted-IoU references with a separate near-error guard."""
import math
import numpy as np
from .conditioned_review import context_groups


def lower_normal_cutoff(values, rate):
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 30 or not np.isfinite(values).all() or not 0 < rate < 1:
        raise ValueError('at least30 finite normal quality values required')
    rank = max(1, min(len(values), math.floor((len(values) + 1) * rate)))
    return float(np.nextafter(np.sort(values)[rank - 1], -np.inf)) - 1e-10


def fit_quality_context_gate(quality, near, normal, environment, roads, *,
                             grouping='cluster', normal_rate=.05,
                             shrinkage=60., near_override=True):
    from .calibrate_recording import conservative_upper_cutoff
    quality, near = np.asarray(quality, float), np.asarray(near, float)
    normal, roads = np.asarray(normal, bool), np.asarray(roads)
    groups = context_groups(environment, grouping)
    if any(v.shape != quality.shape for v in (near, normal, roads, groups)) or shrinkage < 0:
        raise ValueError('quality context calibration dimensions differ')
    if (not np.isfinite(quality).all() or not np.isfinite(near).all()
            or len(np.unique(roads[normal]))<2):
        raise ValueError('finite quality/near scores and separate normal calibration roads required')
    rate = normal_rate / 2 if near_override else normal_rate
    global_cut = lower_normal_cutoff(quality[normal], rate)
    near_cut = conservative_upper_cutoff(near[normal], rate) if near_override else None
    references = {}
    for group in ([] if grouping=='global' else np.unique(groups)):
        take = normal & (groups == group) & ~np.asarray(environment['environment_ood'], bool)
        n = int(take.sum());nr = len(np.unique(roads[take]))
        eligible = n >= 30 and nr >= 2
        local = lower_normal_cutoff(quality[take], rate) if eligible else None
        weight = n / (n + shrinkage) if eligible else 0.
        tau = (1 - weight) * global_cut + weight * local if eligible else global_cut
        references[str(group)] = dict(normal_rows=n, roads=nr, eligible=eligible,
                                     predicted_IoU_cutoff=float(tau), shrinkage_weight=weight)
    return dict(version='RGB-normal-IoU-gate-1', grouping=grouping, groups=references,
                global_predicted_IoU_cutoff=global_cut, near_override=near_override,
                near_override_cutoff=near_cut, normal_pointwise_rate=normal_rate, shrinkage=shrinkage,
                reference_basis='Predicted IoU on separate Cal review-normals, not a universal GT IoU requirement',
                scope='Empirical context reference; Gaussian standardized excess is a ranking score, not a calibrated failure probability')


def apply_quality_context_gate(quality, quality_sd, near, near_sd, environment, spec):
    if spec['version'] != 'RGB-normal-IoU-gate-1':
        raise ValueError('unknown conditional quality gate')
    quality, quality_sd, near, near_sd = [np.asarray(x, float) for x in (quality, quality_sd, near, near_sd)]
    if any(x.shape != quality.shape for x in (quality_sd, near, near_sd)) or not all(
            np.isfinite(x).all() for x in (quality, quality_sd, near, near_sd)):
        raise ValueError('quality gate predictions differ or are nonfinite')
    groups = context_groups(environment, spec['grouping'])
    if groups.shape != quality.shape:
        raise ValueError('quality gate context differs')
    tau = np.array([spec['groups'].get(str(g), {}).get('predicted_IoU_cutoff',
                   spec['global_predicted_IoU_cutoff']) for g in groups])
    tau[np.asarray(environment['environment_ood'], bool)] = spec['global_predicted_IoU_cutoff']
    active = tau > 1e-6
    score = np.where(active, (tau - quality) / np.maximum(quality_sd, .01), -10.)
    request = active & (quality < tau)
    if spec['near_override']:
        near_score = (near - spec['near_override_cutoff']) / np.maximum(near_sd, .01)
        score = np.maximum(score, near_score)
        request |= near >= spec['near_override_cutoff']
    return dict(review_rank_score=score, review_candidate=request,
                effective_predicted_IoU_cutoff=tau, quality_reference_active=active)

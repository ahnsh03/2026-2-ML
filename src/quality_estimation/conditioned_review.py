"""Empirical RGB-context review gates fitted on separate calibration normals.

These gates request review. Group normalization is not an IoU threshold,
calibrated failure probability, or a physical-visibility/safety guarantee.
"""
import numpy as np


def context_groups(environment, grouping):
    if grouping == 'global':
        return np.full(len(environment['environment_cluster']), 'global')
    if grouping == 'cluster':
        return np.asarray(environment['environment_cluster']).astype(str)
    if grouping == 'appearance':
        return np.asarray(environment['appearance_bin']).astype(str)
    if grouping == 'cluster_appearance':
        return np.array([str(c) + ':' + str(a) for c, a in zip(
            environment['environment_cluster'], environment['appearance_bin'])])
    raise ValueError('unknown RGB review context')


def fit_conditioned_gate(score, near_score, normal, environment, roads, *,
                         grouping='global', maximum_normal_rate=.05,
                         minimum_normal=30, minimum_roads=2, shrinkage=60.,
                         near_override=False):
    from .calibrate_recording import conservative_upper_cutoff
    score, near_score = np.asarray(score, float), np.asarray(near_score, float)
    normal, roads = np.asarray(normal, bool), np.asarray(roads)
    groups = context_groups(environment, grouping)
    if any(v.shape != score.shape for v in (near_score, normal, roads, groups)):
        raise ValueError('calibration review dimensions differ')
    if not np.isfinite(score).all() or not np.isfinite(near_score).all():
        raise ValueError('nonfinite calibration score')
    if minimum_normal < 30 or minimum_roads < 2 or shrinkage < 0:
        raise ValueError('insufficient group evidence requirements')
    if len(np.unique(roads[normal]))<minimum_roads:
        raise ValueError('the common normal reference needs separate calibration roads')
    rate = maximum_normal_rate / 2 if near_override else maximum_normal_rate
    global_cut = max(.01, conservative_upper_cutoff(score[normal], rate))
    near_cut = max(.01, conservative_upper_cutoff(near_score[normal], rate)) if near_override else None
    entries = {}
    # A genuine common-cutoff control must not create a second cutoff for
    # non-OOD rows by treating the literal "global" label as a local group.
    for label in ([] if grouping == 'global' else np.unique(groups)):
        take = (groups == label) & normal & ~np.asarray(environment['environment_ood'], bool)
        n = int(take.sum());nr = len(np.unique(roads[take]))
        eligible = n >= minimum_normal and nr >= minimum_roads
        local = max(.01, conservative_upper_cutoff(score[take], rate)) if eligible else None
        weight = n / (n + shrinkage) if eligible else 0.
        threshold = (1 - weight) * global_cut + weight * local if eligible else global_cut
        entries[str(label)] = dict(normal_rows=n, roads=nr, eligible=eligible,
                                  local_cutoff=local, shrinkage_weight=weight,
                                  entry_score=float(threshold))
    return dict(version='RGB-conditioned-review-gate-1', grouping=grouping,
                calibration_normal_rows=int(normal.sum()),
                calibration_normal_roads=len(np.unique(roads[normal])),
                global_entry_score=global_cut, groups=entries, near_override=near_override,
                near_override_cutoff=near_cut, maximum_cal_normal_rate=maximum_normal_rate,
                minimum_normal=minimum_normal, minimum_roads=minimum_roads, shrinkage=shrinkage,
                normal_definition='Explicit study target; preserve target-definition hash alongside this policy',
                scope='Empirical context normalization; shrinkage and temporal dependence prevent groupwise coverage guarantees')


def conditioned_review_score(score, near_score, environment, spec):
    score, near_score = np.asarray(score, float), np.asarray(near_score, float)
    if spec['version'] != 'RGB-conditioned-review-gate-1':
        raise ValueError('unknown review-gate format')
    groups = context_groups(environment, spec['grouping'])
    if any(v.shape != score.shape for v in (near_score, groups)):
        raise ValueError('review-gate input dimensions differ')
    ood = np.asarray(environment['environment_ood'], bool)
    threshold = np.array([spec['groups'].get(str(g), {}).get(
        'entry_score', spec['global_entry_score']) for g in groups], float)
    threshold[ood] = spec['global_entry_score']
    if not np.isfinite(threshold).all() or (threshold <= 0).any():
        raise ValueError('invalid conditional review thresholds')
    normalized = score / threshold
    if spec['near_override']:
        normalized = np.maximum(normalized, near_score / spec['near_override_cutoff'])
    if not np.isfinite(normalized).all():
        raise ValueError('nonfinite normalized review value')
    return dict(normalized_review_score=normalized, effective_entry_score=threshold,
                group=groups, used_group_reference=np.array([
                    not bad and spec['groups'].get(str(g), {}).get('eligible', False)
                    for g, bad in zip(groups, ood)], bool))

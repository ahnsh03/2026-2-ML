"""Report metrics with explicit undefined cases and review-budget ceilings."""
import numpy as np


def quality_summary(truth, prediction, roads):
    truth = np.asarray(truth, float)
    prediction = np.asarray(prediction, float)
    roads = np.asarray(roads)
    if truth.ndim != 1 or prediction.shape != truth.shape or roads.shape != truth.shape:
        raise ValueError('aligned scalar quality arrays required')
    if not np.isfinite(prediction).all() or np.isinf(truth).any():
        raise ValueError('quality predictions must be finite; only undefined GT may be NaN')
    defined = np.isfinite(truth)
    if ((truth[defined] < 0) | (truth[defined] > 1)).any() or ((prediction < 0) | (prediction > 1)).any():
        raise ValueError('quality values outside IoU range')
    errors = np.abs(truth - prediction)
    by_road = {str(road): float(np.mean(errors[(roads == road) & defined]))
               for road in np.unique(roads) if np.any((roads == road) & defined)}
    return dict(rows=len(truth), defined_rows=int(defined.sum()), undefined_gt_rows=int((~defined).sum()),
                frame_mae=float(np.mean(errors[defined])) if defined.any() else None,
                road_macro_mae=float(np.mean(list(by_road.values()))) if by_road else None,
                mae_by_road=by_road,
                undefined_policy='Empty GT+prediction union has undefined IoU; never replaced by perfect quality.')


def binary_review_summary(events, selected):
    events = np.asarray(events)
    selected = np.asarray(selected)
    if events.dtype != bool or selected.dtype != bool or events.ndim != 1 or selected.shape != events.shape:
        raise ValueError('aligned boolean event and selection arrays required')
    positives = int(events.sum())
    budget = int(selected.sum())
    found = int((events & selected).sum())
    negatives = len(events) - positives
    ceiling_count = min(positives, budget)
    return dict(population=len(events), event_rows=positives, selected_rows=budget, selected_events=found,
                recall=found/positives if positives else None,
                precision=found/budget if budget else None,
                normal_selection_rate=int((~events & selected).sum())/negatives if negatives else None,
                recall_ceiling_at_budget=ceiling_count/positives if positives else None,
                fraction_of_attainable_events=found/ceiling_count if ceiling_count else None)


def verify_paired_ids(left, right):
    left = list(left)
    right = list(right)
    if len(set(left)) != len(left) or len(set(right)) != len(right) or left != right:
        raise ValueError('paired evidence must have identical, unique IDs in identical order')

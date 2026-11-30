"""Validate blinded visibility-review annotations without admitting training data.

Annotations are reviewer declarations, not certified physical visibility truth.
The first stage is locked before showing the perception prediction. This is
procedural blinding; a local HTML package cannot enforce adversarial blinding.
"""
from collections import Counter
from datetime import datetime
import hashlib
import json
import math


VERSION = 'visibility-review-annotations-1'
VISIBILITY = ('visible', 'mixed', 'not_visible', 'no_marking', 'uncertain')
ALIGNMENT = ('consistent', 'suspect', 'uncertain')
JUDGMENT = ('present', 'absent', 'uncertain')


def stage1_digest(packet_sha256, case_id, stage1):
    value = dict(packet_sha256=packet_sha256, case_id=case_id, stage1=stage1)
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _stamp(value):
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError('ISO timestamp required') from exc
    if result.tzinfo is None:
        raise ValueError('timezone required for a review timestamp')
    return result


def _polygons(values):
    if not isinstance(values, list) or len(values) > 64:
        raise ValueError('bounded polygon list required')
    for polygon in values:
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 128:
            raise ValueError('a polygon needs3..128 ordered vertices')
        for p in polygon:
            if (not isinstance(p, list) or len(p) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
                    or not 0 <= p[0] <= 639 or not 0 <= p[1] <= 359):
                raise ValueError('polygon coordinates must lie on the640x360 review image')
        area2 = sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(polygon, polygon[1:]+polygon[:1]))
        if abs(area2) < 8:
            raise ValueError('degenerate polygon')


def validate_annotations(document, packet_sha256, case_ids):
    """Validate a partial or complete review export. Never authorize model fitting."""
    if (not isinstance(document, dict) or document.get('version') != VERSION
            or document.get('packet_sha256') != packet_sha256):
        raise ValueError('annotation schema or source packet differs')
    if (document.get('reviewer_kind') not in ('human', 'assistant_proposal')
            or not isinstance(document.get('reviewer_id'), str)
            or not document['reviewer_id'].strip()):
        raise ValueError('explicit reviewer identity and declared kind required')
    case_ids = set(case_ids)
    entries = document.get('annotations')
    if not isinstance(entries, list):
        raise ValueError('annotation list required')
    seen = set()
    stage1_keys = {'near_visibility', 'GT_alignment', 'not_visible_polygons',
                   'uncertain_polygons', 'notes', 'locked_utc'}
    stage2_keys = {'near_FN', 'near_FP', 'far_only_degradation', 'notes', 'completed_utc'}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'case_id', 'stage1', 'stage1_sha256', 'stage2'}:
            raise ValueError('two locked review stages required')
        case_id = entry['case_id']
        if case_id not in case_ids or case_id in seen:
            raise ValueError('unknown or duplicate review case')
        seen.add(case_id)
        one, two = entry['stage1'], entry['stage2']
        if (not isinstance(one, dict) or set(one) != stage1_keys
                or not isinstance(two, dict) or set(two) != stage2_keys):
            raise ValueError('review-stage fields differ')
        if one['near_visibility'] not in VISIBILITY or one['GT_alignment'] not in ALIGNMENT:
            raise ValueError('unknown visibility or alignment judgment')
        for key in ['near_FN', 'near_FP', 'far_only_degradation']:
            if two[key] not in JUDGMENT:
                raise ValueError('unknown error judgment')
        if not isinstance(one['notes'], str) or not isinstance(two['notes'], str):
            raise ValueError('review notes must be strings')
        if len(one['notes']) > 10000 or len(two['notes']) > 10000:
            raise ValueError('review notes exceed the bounded export format')
        _polygons(one['not_visible_polygons']); _polygons(one['uncertain_polygons'])
        if _stamp(one['locked_utc']) > _stamp(two['completed_utc']):
            raise ValueError('visibility must be locked before prediction review')
        if entry['stage1_sha256'] != stage1_digest(packet_sha256, case_id, one):
            raise ValueError('locked visibility annotation changed after stage1')
    return dict(total_cases=len(case_ids), completed_cases=len(seen),
                remaining_cases=len(case_ids)-len(seen),
                reviewer_id=document['reviewer_id'], reviewer_kind=document['reviewer_kind'],
                automatic_training_admission=False,
                physical_visibility_truth_certified=False)


def compare_reviewers(first, second, packet_sha256, case_ids):
    """Describe agreement; disagreement and uncertainty are not normal labels."""
    a = validate_annotations(first, packet_sha256, case_ids)
    b = validate_annotations(second, packet_sha256, case_ids)
    if a['reviewer_id'] == b['reviewer_id']:
        raise ValueError('different declared reviewers required for an agreement check')
    one = {r['case_id']: r for r in first['annotations']}
    two = {r['case_id']: r for r in second['annotations']}
    shared = sorted(set(one) & set(two))
    counts = Counter()
    disagreements = []
    for case in shared:
        uncertain = False
        mismatch = False
        for stage, keys in [('stage1', ['near_visibility', 'GT_alignment']),
                            ('stage2', ['near_FN', 'near_FP', 'far_only_degradation'])]:
            for key in keys:
                x, y = one[case][stage][key], two[case][stage][key]
                counts[key+'_equal'] += x == y
                uncertain |= 'uncertain' in (x, y)
                mismatch |= x != y
        if uncertain:
            counts['uncertain_cases'] += 1
        if mismatch:
            disagreements.append(case)
    return dict(shared_cases=len(shared), counts=dict(counts),
                disagreements=disagreements,
                unpaired_cases=sorted(set(case_ids)-set(shared)),
                both_reviews_complete=len(shared) == len(set(case_ids)) and bool(shared),
                both_reviewers_declare_human=all(r['reviewer_kind'] == 'human' for r in [a, b]),
                reviewer_identity_verified=False, polygon_agreement_measured=False,
                requires_adjudication=bool(not shared or disagreements or counts['uncertain_cases']
                    or len(shared) != len(set(case_ids))
                    or any(one[c]['stage1']['GT_alignment'] != 'consistent'
                           or two[c]['stage1']['GT_alignment'] != 'consistent' for c in shared)),
                automatic_training_admission=False,
                physical_visibility_truth_certified=False)

import copy

import pytest

from quality_estimation.visibility_label_qa import (
    compare_reviewers, stage1_digest, validate_annotations)


def document():
    one = dict(near_visibility='mixed', GT_alignment='consistent',
               not_visible_polygons=[[[0, 0], [639, 0], [639, 80], [0, 80]]],
               uncertain_polygons=[], notes='가시성 먼저', locked_utc='2026-11-30T08:00:00Z')
    return dict(version='visibility-review-annotations-1', packet_sha256='packet',
                reviewer_id='reviewerA', reviewer_kind='human', annotations=[dict(
                    case_id='case1', stage1=one,
                    stage1_sha256=stage1_digest('packet', 'case1', one),
                    stage2=dict(near_FN='absent', near_FP='absent', far_only_degradation='present',
                                notes='', completed_utc='2026-11-30T08:00:02Z'))])


def test_partial_export_never_becomes_training_truth():
    result = validate_annotations(document(), 'packet', ['case1', 'case2'])
    assert result['completed_cases'] == 1 and result['remaining_cases'] == 1
    assert not result['automatic_training_admission']
    assert not result['physical_visibility_truth_certified']


@pytest.mark.parametrize('change', ['stage1', 'packet', 'time', 'polygon', 'duplicate'])
def test_reject_stale_or_invalid_annotations(change):
    d = document()
    entry = d['annotations'][0]
    if change == 'stage1':
        entry['stage1']['near_visibility'] = 'visible'
    elif change == 'packet':
        d['packet_sha256'] = 'different'
    elif change == 'time':
        entry['stage2']['completed_utc'] = '2026-11-30T07:59:59Z'
    elif change == 'polygon':
        entry['stage1']['not_visible_polygons'][0][0][0] = -1
        entry['stage1_sha256'] = stage1_digest('packet', 'case1', entry['stage1'])
    else:
        d['annotations'].append(copy.deepcopy(entry))
    with pytest.raises(ValueError):
        validate_annotations(d, 'packet', ['case1'])


def test_disagreement_is_not_counted_as_a_normal():
    a, b = document(), document()
    b['reviewer_id'] = 'reviewerB'
    b['annotations'][0]['stage2']['near_FN'] = 'uncertain'
    result = compare_reviewers(a, b, 'packet', ['case1'])
    assert result['shared_cases'] == 1
    assert result['requires_adjudication']
    assert result['counts']['uncertain_cases'] == 1
    assert result['disagreements'] == ['case1']
    assert not result['automatic_training_admission']


def test_same_reviewer_and_assistant_proposals_do_not_become_human_consensus():
    a, b = document(), document()
    with pytest.raises(ValueError):
        compare_reviewers(a, b, 'packet', ['case1'])
    b['reviewer_id'] = 'proposal'
    b['reviewer_kind'] = 'assistant_proposal'
    result = compare_reviewers(a, b, 'packet', ['case1'])
    assert not result['both_reviewers_declare_human']
    assert not result['physical_visibility_truth_certified']


def test_zero_overlap_is_not_an_agreement():
    a, b = document(), document()
    b['reviewer_id'] = 'reviewerB'
    b['annotations'] = []
    result = compare_reviewers(a, b, 'packet', ['case1'])
    assert result['shared_cases'] == 0
    assert result['unpaired_cases'] == ['case1']
    assert not result['both_reviews_complete']
    assert result['requires_adjudication']

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quality_estimation.capture_episode_replay import (
    ReferenceClipRecorder, replay_capture_session)
from quality_estimation.event_recording import ClipRecorder
from quality_estimation.camera_udp import utc


def policy_context():
    context = dict(perception_identity={'checkpoint_sha256': 'nn'},
                   bundle_manifest_sha256='gp', review_target_names=['near', 'far', 'offroad'])
    recording = dict(version='review-recording-policy-1',
        perception_checkpoint_sha256='nn', bundle_manifest_sha256='gp',
        entry_score=.6, exit_score=.54, consecutive_frames=2,
        cooldown_seconds=0, maximum_prediction_gap_seconds=3,
        continuous_failure_recording=True, exit_consecutive_frames=3)
    audit = dict(enabled=False, perception_checkpoint_sha256='nn', bundle_manifest_sha256='gp',
                 information_gain_threshold_nats=1., cooldown_seconds=30., maximum_requests=10)
    return context, recording, audit, dict(mode='supported_utility', beta=0.)


def frames(scores, times=None):
    times = times if times is not None else [i*.5 for i in range(len(scores))]
    result = []
    for i, (score, t) in enumerate(zip(scores, times)):
        result.append(dict(elapsed=t, JPEG=('jpeg'+str(i)).encode(), sample_id='x'+str(i),
            requested_utc=utc(), reference=dict(image='x.png', sha256='0'*64,
                input_transform='capture-png-jpeg90'), prediction=dict(
                    estimated_iou=.8, quality_predictive_scale=.03,
                    interval90_lower=.7, interval90_upper=.9,
                    review_score=score, utility_latent_sd=.1, error_task_scores=[score, 0., 0.])))
    return result


def replay(tmp_path, rows):
    c, p, a, r = policy_context()
    # Unit-test storage capacity independently of the host's available space.
    with patch('quality_estimation.capture_episode_replay.shutil.disk_usage',
               return_value=SimpleNamespace(free=100*1024**3)):
        return replay_capture_session(rows, c, p, a, r, tmp_path/'replay')


def test_hysteresis_context_is_not_an_active_error(tmp_path):
    events, trace = replay(tmp_path, frames([.7, .7, .5, .5, .5, .1], [0., .5, 1., 1.5, 2., 13.]))
    assert [r['predicted_active'] for r in trace] == [False, True, True, True, False, False]
    assert trace[4]['referenced_recording_active']
    assert not trace[5]['referenced_recording_active']
    assert sum(r['new_review_request'] for r in trace) == 1
    assert len(events) == 1
    assert not list(tmp_path.rglob('*.jpg'))
    status = json.loads((tmp_path/'replay/status.json').read_text())
    assert status['event_raw_bytes'] == 0
    assert status['referenced_JPEG_bytes'] > 0
    assert status['realized_inference_hz'] is None


def test_tick_gap_deactivates_prediction_and_does_not_invent_followup_frames(tmp_path):
    events, trace = replay(tmp_path, frames([.7, .7, .7], [0., .5, 4.]))
    assert [r['predicted_active'] for r in trace] == [False, True, False]
    assert events[-1]['receipt']['reason'] == 'capture_sequence_ended'
    assert events[-1]['receipt']['frames'] == 3


def test_continuing_episode_rolls_segments_with_original_overlap(tmp_path):
    events, trace = replay(tmp_path, frames([.7]*161))
    assert len(events) >= 3
    assert sum(r['new_review_request'] for r in trace) == 1
    assert any(r['continuation'] for r in trace) or len(events) > 1
    all_ids = []
    for p in (tmp_path/'replay/archive/events').glob('*/frame_references.jsonl'):
        ids = [json.loads(s)['sample_id'] for s in p.read_text().splitlines()]
        all_ids += ids
    assert len(all_ids) > len(set(all_ids))


@pytest.mark.parametrize('change', ['label', 'time', 'duplicate', 'prediction_label'])
def test_reject_bad_replay_before_creating_output(tmp_path, change):
    rows = frames([.7, .7])
    if change == 'label':
        rows[0]['GT'] = 'forbidden'
    elif change == 'time':
        rows[1]['elapsed'] = rows[0]['elapsed']
    elif change == 'duplicate':
        rows[1]['sample_id'] = rows[0]['sample_id']
    else:
        rows[0]['prediction']['ground_truth_IoU'] = .2
    with pytest.raises(ValueError):
        replay(tmp_path, rows)
    assert not (tmp_path/'replay').exists()


@pytest.mark.parametrize('limit', [50, 10000])
def test_reference_windows_and_quotas_match_actual_byte_recorder(tmp_path, limit):
    actual = ClipRecorder(tmp_path/'actual', pre_seconds=1., post_seconds=1., hz=10.,
                          maximum_clip_seconds=3., minimum_free_bytes=0, maximum_bytes=limit)
    reference = ReferenceClipRecorder.from_empty(ClipRecorder(
        tmp_path/'ref', pre_seconds=1., post_seconds=1., hz=10.,
        maximum_clip_seconds=3., minimum_free_bytes=0, maximum_bytes=limit))
    for i in range(21):
        for recorder in [actual, reference]:
            t = i*.2
            recorder.observe(b'0123456789', dict(sample_id=str(i)), t)
            if i in [3, 8, 15]:
                recorder.trigger(dict(version='rgb-review-trigger-1', created_utc=utc(),
                    metadata={}, sample_id=str(i)), t)
        assert actual.total == reference.total
        assert actual.stopped_reason == reference.stopped_reason
        assert (actual.active is None) == (reference.active is None)
    actual.close(); reference.close()
    arows = [[json.loads(s) for s in p.read_text().splitlines()]
             for p in sorted((tmp_path/'actual').glob('*/frames.jsonl'))]
    rrows = [[json.loads(s) for s in p.read_text().splitlines()]
             for p in sorted((tmp_path/'ref').glob('*/frame_references.jsonl'))]
    assert len(arows) == len(rrows)
    for a, r in zip(arows, rrows):
        for row in a:
            row.pop('image')
        assert a == r
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path/'actual').glob('*/*.jpg'))


@pytest.mark.parametrize('field,value', [('error_task_scores', [1., 0.]),
                                       ('error_task_scores', [float('nan'), 0., 0.]),
                                       ('utility_latent_sd', -.1),
                                       ('quality_predictive_scale', float('nan'))])
def test_reject_invalid_prediction_payload_without_writing_session(tmp_path, field, value):
    rows = frames([.7, .7])
    rows[0]['prediction'][field] = value
    with pytest.raises(ValueError):
        replay(tmp_path, rows)
    assert not (tmp_path/'replay').exists()

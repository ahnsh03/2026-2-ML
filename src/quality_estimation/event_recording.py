"""Bounded RGB event clips. Stores original bytes and never controls a vehicle.

An event is a review request, not proof of perception failure. Event scores are
not probabilities unless the versioned model explicitly defines them that way.
"""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import shutil

from .camera_udp import atomic_json, utc


def recording_priority(prediction, review_policy):
    """Same pointwise exploitation priority as the versioned review policy.

    Conditional information audit is a closed-window operation; its1Hz RGB
    evidence is retained separately and is not a real-time clip probability.
    """
    score=float(prediction['review_score'])
    if review_policy['mode']=='supported_utility':
        score+=float(review_policy['beta'])*float(prediction['utility_latent_sd'])
    if not math.isfinite(score):raise ValueError('nonfinite recording priority')
    return score


class ReviewTrigger:
    """Consecutive-score gate with a bounded cooldown and immutable identities."""
    def __init__(self, policy, context):
        self.policy = dict(policy)
        self.context = dict(context)
        if policy.get('version') != 'review-recording-policy-1':
            raise ValueError('unknown recording policy')
        for key in ('perception_checkpoint_sha256', 'bundle_manifest_sha256'):
            if policy.get(key) != context.get(key):
                raise ValueError('recording policy/model identity differs: ' + key)
        self.threshold = float(policy['entry_score'])
        self.hits_required = policy['consecutive_frames']
        self.cooldown = float(policy['cooldown_seconds'])
        self.max_gap = float(policy.get('maximum_prediction_gap_seconds', 3.))
        if (not math.isfinite(self.threshold) or self.threshold < 0
                or type(self.hits_required) is not int or self.hits_required < 1
                or not math.isfinite(self.cooldown) or self.cooldown < 0
                or not math.isfinite(self.max_gap) or self.max_gap <= 0):
            raise ValueError('invalid recording gate bounds')
        self.hits = 0
        self.last_time = None
        self.last_trigger = -float('inf')
        self.last_sample = None

    def update(self, sample_id, score, elapsed, *, metadata=None):
        if not math.isfinite(score) or not math.isfinite(elapsed):
            raise ValueError('finite trigger score and clock required')
        if sample_id == self.last_sample:
            raise ValueError('duplicate trigger prediction')
        if self.last_time is not None and elapsed <= self.last_time:
            raise ValueError('trigger clock must advance')
        if self.last_time is not None and elapsed - self.last_time > self.max_gap:
            self.hits = 0
        self.last_time = elapsed
        self.last_sample = sample_id
        self.hits = self.hits + 1 if score >= self.threshold else 0
        if self.hits < self.hits_required or elapsed - self.last_trigger < self.cooldown:
            return None
        self.last_trigger = elapsed
        self.hits = 0
        return dict(version='rgb-review-trigger-1', sample_id=sample_id,
                    created_utc=utc(), reason='predicted_supported_error_review',
                    score=float(score), entry_score=self.threshold,
                    score_is_probability=False, context=self.context,
                    metadata=dict(metadata or {}), uses_ground_truth=False,
                    automatic_training_admission=False)


class ClipRecorder:
    """A small RAM prebuffer and original-JPEG pre/post clips, with strict quotas.

    Arrival clocks are receiver-local monotonic times; ROS headers are retained
    as metadata without treating them as synchronized exposure timestamps.
    """
    def __init__(self, root, *, pre_seconds=5., post_seconds=10., hz=10.,
                 maximum_clip_seconds=30., maximum_bytes=2 * 1024**3,
                 minimum_free_bytes=20 * 1024**3, ring_bytes=32 * 1024**2):
        if (not all(math.isfinite(v) for v in [pre_seconds, post_seconds, hz, maximum_clip_seconds])
                or pre_seconds < 0 or post_seconds <= 0 or hz <= 0
                or maximum_clip_seconds < pre_seconds + post_seconds
                or maximum_bytes <= 0 or minimum_free_bytes < 0 or ring_bytes <= 0):
            raise ValueError('invalid clip limits')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.pre, self.post, self.hz, self.max_clip = pre_seconds, post_seconds, hz, maximum_clip_seconds
        self.max_bytes, self.min_free, self.ring_limit = maximum_bytes, minimum_free_bytes, ring_bytes
        self.ring = deque()
        self.ring_size = 0
        self.total = 0
        self.last_sample = -float('inf')
        self.active = None
        self.episodes = 0
        self.events = []
        self.stopped_reason = None

    def observe(self, data, metadata, elapsed):
        if not math.isfinite(elapsed):
            raise ValueError('finite receiver clock required')
        if self.active and elapsed > self.active['until']:
            self._finish('post_window_complete')
        if elapsed - self.last_sample < 1 / self.hz:
            return
        self.last_sample = elapsed
        frame = dict(data=bytes(data), metadata=dict(metadata), elapsed=float(elapsed))
        self.ring.append(frame)
        self.ring_size += len(data)
        while self.ring and (elapsed - self.ring[0]['elapsed'] > self.pre
                             or self.ring_size > self.ring_limit):
            self.ring_size -= len(self.ring.popleft()['data'])
        if self.active:
            self._write(frame)

    def trigger(self, event, elapsed):
        if event.get('version') != 'rgb-review-trigger-1' or not math.isfinite(elapsed):
            raise ValueError('valid review trigger required')
        # A malformed/late journal must not silently create an unrelated clip.
        created = datetime.fromisoformat(event['created_utc'])
        if created.tzinfo is None:
            raise ValueError('trigger timestamp must include timezone')
        age = (datetime.now(timezone.utc) - created).total_seconds()
        if age < -2 or age > self.pre:
            self.events.append(dict(status='rejected_stale_trigger', event=event))
            return False
        if self.stopped_reason:
            self.events.append(dict(status='rejected_quota', reason=self.stopped_reason, event=event))
            return False
        if self.active:
            self.active['triggers'].append(event)
            self.active['until'] = min(elapsed + self.post, self.active['start'] + self.max_clip - self.pre)
            return True
        self.episodes += 1
        destination = self.root / ('episode_' + str(self.episodes).zfill(5))
        destination.mkdir()
        self.active = dict(destination=destination, start=float(elapsed), until=elapsed + self.post,
                           triggers=[event], rows=[], bytes=0)
        for frame in list(self.ring):
            if self.active is None:
                break
            self._write(frame)
        return self.active is not None

    def _write(self, frame):
        data = frame['data']
        if self.total + len(data) > self.max_bytes:
            self.stopped_reason = 'event_byte_limit'
            self._finish(self.stopped_reason)
            return
        if shutil.disk_usage(self.root).free < self.min_free:
            self.stopped_reason = 'low_disk'
            self._finish(self.stopped_reason)
            return
        state = self.active
        name = 'frame_' + str(len(state['rows'])).zfill(6) + '.jpg'
        path = state['destination'] / name
        with path.open('xb') as stream:
            stream.write(data)
        state['rows'].append(dict(image=name, sha256=hashlib.sha256(data).hexdigest(),
                                  bytes=len(data), receiver_elapsed_seconds=frame['elapsed'], **frame['metadata']))
        state['bytes'] += len(data)
        self.total += len(data)

    def _finish(self, reason):
        if self.active is None:
            return
        state = self.active
        rows = state['rows']
        (state['destination'] / 'frames.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
        receipt = dict(version='rgb-review-clip-1', reason=reason, triggers=state['triggers'],
                       frames=len(rows), original_jpeg_bytes=state['bytes'], target_hz=self.hz,
                       first_receiver_elapsed=rows[0]['receiver_elapsed_seconds'] if rows else None,
                       last_receiver_elapsed=rows[-1]['receiver_elapsed_seconds'] if rows else None,
                       pre_seconds=self.pre, post_seconds=self.post, uses_ground_truth=False,
                       original_bytes_preserved=True, emits_vehicle_commands=False)
        atomic_json(state['destination'] / 'clip.json', receipt)
        self.events.append(dict(status='recorded', episode=state['destination'].name, receipt=receipt))
        self.active = None

    def close(self):
        self._finish('receiver_stopped')
        result = dict(events=self.events, episodes=self.episodes, original_jpeg_bytes=self.total,
                      stopped_reason=self.stopped_reason, ram_buffer_bytes=self.ring_size)
        atomic_json(self.root / 'recording.json', result)
        return result

"""Reference-only replay of the production monitor at recorded capture cadence.

This is an offline diagnostic, not a live clip-rate benchmark. No labels are
accepted here. JPEG bytes enter the real RAM ring but are not copied to disk.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import shutil

from .camera_udp import atomic_json
from .event_monitor import EventOnlyMonitor
from .event_recording import ClipRecorder


class ReferenceClipRecorder(ClipRecorder):
    """Keep the production ring/window logic, writing references instead of RGB."""

    @classmethod
    def from_empty(cls, recorder):
        if (recorder.total or recorder.ring or recorder.active is not None
                or recorder.episodes or recorder.events):
            raise ValueError('replace only a newly constructed empty recorder')
        result = cls.__new__(cls)
        result.__dict__.update(recorder.__dict__)
        return result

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
        state['rows'].append(dict(
            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
            receiver_elapsed_seconds=frame['elapsed'], **frame['metadata']))
        state['bytes'] += len(data)
        self.total += len(data)

    def _finish(self, reason):
        if self.active is None:
            return
        state = self.active
        rows = state['rows']
        (state['destination'] / 'frame_references.jsonl').write_text(
            ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
        receipt = dict(
            version='capture-replay-reference-clip-1', reason=reason,
            triggers=state['triggers'], frames=len(rows),
            referenced_JPEG_bytes=state['bytes'], RGB_files_written=0,
            target_hz=self.hz,
            first_receiver_elapsed=rows[0]['receiver_elapsed_seconds'] if rows else None,
            last_receiver_elapsed=rows[-1]['receiver_elapsed_seconds'] if rows else None,
            pre_seconds=self.pre, post_seconds=self.post,
            uses_ground_truth=False, emits_vehicle_commands=False,
            original_bytes_preserved=False,
            scope='References to canonicalized capture RGB; no recorded live originals.')
        atomic_json(state['destination'] / 'clip.json', receipt)
        self.events.append(dict(status='referenced', episode=state['destination'].name,
                                receipt=receipt))
        self.active = None

    def close(self):
        self._finish('capture_sequence_ended')
        result = dict(events=self.events, episodes=self.episodes,
                      referenced_JPEG_bytes=self.total, RGB_files_written=0,
                      stopped_reason=self.stopped_reason, ram_buffer_bytes=self.ring_size)
        atomic_json(self.root / 'recording.json', result)
        return result


def replay_capture_session(frames, context, recording_policy, audit_policy,
                           review_policy, output, *, tick_seconds=.1):
    """Consume chronological (elapsed, JPEG, prediction, RGB-reference) entries.

    Only elapsed/JPEG/prediction/reference/sample_id/requested_utc are accepted.
    Predictions must already have been frozen without loading evaluation labels.
    Zero inference latency is an explicit replay assumption, not a measurement.
    The session ends at its last observed frame; missing post-context is not
    invented. Each condition must be replayed as its own monitor session.
    """
    if not math.isfinite(tick_seconds) or not 0 < tick_seconds <= .1:
        raise ValueError('tick resolution must be positive and at most0.1 seconds')
    frames = list(frames)
    if not frames:
        raise ValueError('nonempty chronological capture session required')
    required = {'elapsed', 'JPEG', 'prediction', 'reference', 'sample_id', 'requested_utc'}
    seen = set()
    previous = -float('inf')
    for frame in frames:
        if set(frame) != required:
            raise ValueError('capture replay accepts no labels or simulator environment')
        elapsed = frame['elapsed']
        if not math.isfinite(elapsed) or elapsed < 0 or elapsed <= previous:
            raise ValueError('capture timestamps must strictly advance')
        if frame['sample_id'] in seen:
            raise ValueError('capture sample IDs must be unique')
        if not isinstance(frame['JPEG'], bytes) or not frame['JPEG']:
            raise ValueError('canonical JPEG bytes required')
        reference = frame['reference']
        if (not isinstance(reference, dict)
                or set(reference) != {'image', 'sha256', 'input_transform'}
                or reference['input_transform'] != 'capture-png-jpeg90'):
            raise ValueError('hashed Capture-PNG JPEG90 reference required')
        prediction_keys = {'estimated_iou', 'quality_predictive_scale', 'interval90_lower',
                           'interval90_upper', 'review_score', 'error_task_scores', 'utility_latent_sd'}
        if not isinstance(frame['prediction'], dict) or set(frame['prediction']) != prediction_keys:
            raise ValueError('replay prediction accepts only the seven GT-free monitor fields')
        prediction = frame['prediction']
        tasks = prediction['error_task_scores']
        if (not isinstance(tasks, list) or len(tasks) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in tasks)
                or any(type(prediction[k]) not in (int, float) or not math.isfinite(prediction[k])
                       for k in prediction_keys-{'error_task_scores'})
                or prediction['quality_predictive_scale'] < 0 or prediction['utility_latent_sd'] < 0
                or not 0 <= prediction['interval90_lower'] <= prediction['interval90_upper'] <= 1):
            raise ValueError('finite scalar predictions, three error scores and valid intervals required')
        seen.add(frame['sample_id'])
        previous = elapsed
    output = Path(output)
    monitor = EventOnlyMonitor(output, context, recording_policy, audit_policy,
                               review_policy, enable_gt_audit=False)
    monitor.recorder = ReferenceClipRecorder.from_empty(monitor.recorder)
    atomic_json(output / 'archive/archive.json', dict(
        schema='capture-episode-reference-replay-1',
        transport='offline_capture_cadence_not_live_ROS',
        inference_latency_assumption_seconds=0, uses_ground_truth=False,
        RGB_files_written=0, emits_vehicle_commands=False))
    trace = []
    clock = float(frames[0]['elapsed'])
    try:
        for frame in frames:
            elapsed = float(frame['elapsed'])
            while clock + tick_seconds < elapsed:
                clock += tick_seconds
                monitor.tick(clock)
            metadata = dict(sample_id=frame['sample_id'],
                            RGB_reference=frame['reference'],
                            received_utc=frame['requested_utc'])
            monitor.observe(frame['JPEG'], metadata, elapsed)
            source = monitor.latest_frame()
            if source is None or source['elapsed'] != elapsed:
                raise ValueError('capture cadence exceeds the recorder sampling limit')
            response = dict(
                source_id=source['source_id'], perception_identity=monitor.identity,
                bundle_manifest_sha256=monitor.bundle,
                rgb_sha256=hashlib.sha256(frame['JPEG']).hexdigest(),
                prediction=frame['prediction'],
                acquisition=dict(session_id=output.name))
            if context.get('service_instance_id') is not None:
                response['service_instance_id'] = context['service_instance_id']
            event = monitor.accept(response, source, elapsed)
            monitor.tick(elapsed)
            trace.append(dict(
                sample_id=frame['sample_id'], elapsed=elapsed,
                predicted_active=monitor.failure_active,
                referenced_recording_active=monitor.recorder.active is not None,
                new_review_request=bool(event and event['accepted'] and not event['continuation']),
                continuation=bool(event and event['accepted'] and event['continuation'])))
            clock = elapsed
    finally:
        monitor.close()
    for filename in ['status.json', 'archive/receiver_done.json', 'review/status.json']:
        path = output / filename
        status = json.loads(path.read_text())
        status.update(referenced_JPEG_bytes=monitor.recorder.total, event_raw_bytes=0,
                      realized_inference_hz=None, replay_reference_only=True,
                      source_age_seconds=None, inference_latency_is_simulated=True,
                      observed_capture_span_seconds=frames[-1]['elapsed']-frames[0]['elapsed'],
                      scope='Reference-only offline replay; counters are not actual online recordings.')
        atomic_json(path, status)
    atomic_json(output / 'capture_replay.json', dict(
        version='production-monitor-capture-replay-1',
        created_utc=datetime.now(timezone.utc).isoformat(), rows=len(trace),
        observed_span_seconds=frames[-1]['elapsed'] - frames[0]['elapsed'],
        tick_seconds=tick_seconds, inference_latency_assumption_seconds=0,
        GT_audit_enabled=False, RGB_files_written=0, trace=trace,
        source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ['capture_episode_replay.py', 'event_monitor.py', 'event_recording.py']},
        scope='Opened-data capture-cadence diagnostic; not live clip accuracy or safety evidence.'))
    return monitor.recorder.events, trace

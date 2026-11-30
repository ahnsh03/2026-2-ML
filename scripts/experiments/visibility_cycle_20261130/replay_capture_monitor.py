"""Replay frozen GT-free predictions through the production monitor without RGB copies."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json

import cv2
import numpy as np

from quality_estimation.capture_episode_replay import replay_capture_session
from quality_estimation.image_io import resolve_input, decoded_pixel_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['frames', 'data-root', 'context', 'recording-policy', 'audit-policy', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve previous replay outputs')
    required = {'session_id', 'sample_id', 'elapsed', 'requested_utc', 'image',
                'sha256', 'input_pixel_sha256', 'prediction'}
    rows = [json.loads(s) for s in a.frames.read_text().splitlines() if s.strip()]
    if not rows or any(set(r) != required for r in rows):
        raise ValueError('strict RGB/prediction-only replay manifest required')
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate replay sample ID')
    sessions = defaultdict(list)
    for row in rows:
        sid = row['session_id']
        if not isinstance(sid, str) or not sid or len(sid) > 200 or any(c not in
                'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in sid):
            raise ValueError('safe opaque session ID required')
        sessions[sid].append(row)
    context = json.loads(a.context.read_text())
    context = context.get('service_context', context)
    policy = json.loads(a.recording_policy.read_text())
    audit = json.loads(a.audit_policy.read_text())
    a.output.mkdir(parents=True)
    records = []
    for sid, items in sessions.items():
        frames = []
        for row in items:
            path = resolve_input(a.data_root, row['image'])
            original = path.read_bytes()
            if hashlib.sha256(original).hexdigest() != row['sha256']:
                raise ValueError('original capture RGB hash differs')
            source = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_UNCHANGED)
            if source is None or source.shape[:2] != (720, 1280):
                raise ValueError('fixed front capture geometry required')
            ok, encoded = cv2.imencode('.jpg', source[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError('JPEG90 encoding failed')
            rgb = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if decoded_pixel_sha256(rgb) != row['input_pixel_sha256']:
                raise ValueError('canonical RGB differs from frozen prediction inputs')
            frames.append(dict(elapsed=row['elapsed'], JPEG=encoded.tobytes(),
                prediction=row['prediction'], sample_id=row['sample_id'],
                requested_utc=row['requested_utc'], reference=dict(
                    image=row['image'], sha256=row['sha256'], input_transform='capture-png-jpeg90')))
        events, trace = replay_capture_session(frames, context, policy, audit,
                                               context['review_policy'], a.output/sid)
        records.append(dict(session_id=sid, rows=len(trace), segments=len(events),
                            active_frames=sum(r['predicted_active'] for r in trace)))
        print(sid, len(trace), len(events), flush=True)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = dict(version='capture-monitor-replay-receipt-1', rows=len(rows),
        sessions=records, input_manifest_sha256=sha(a.frames), context_sha256=sha(a.context),
        recording_policy_sha256=sha(a.recording_policy), audit_policy_sha256=sha(a.audit_policy),
        source_sha256=sha(Path(__file__)), uses_ground_truth=False,
        simulator_environment_inputs=False, original_RGB_copies=0,
        JPEG_input_pixels_verified_for_all_rows=True, online_policy_changed=False,
        inference_latency_assumption_seconds=0,
        scope='Capture-cadence reference replay on opened data; not a live recording evaluation.')
    (a.output/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    (a.output/'_SUCCESS').write_text(sha(a.output/'receipt.json')+'\n')


if __name__ == '__main__':
    main()

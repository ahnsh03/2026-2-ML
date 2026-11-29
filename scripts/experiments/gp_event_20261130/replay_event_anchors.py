"""Replay retained event anchors, including acknowledged GP label plans.

Idle RGB is deliberately unavailable. This verifies the archived trigger
anchors only; it cannot establish all-frame replay or actual GT accuracy.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json

import numpy as np

from common.bridge import sha256_file
from quality_estimation.live_service import LiveGPScorer


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def difference(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        raise ValueError('prediction shape changed')
    if a.dtype.kind in 'bUS' or b.dtype.kind in 'bUS':
        if not np.array_equal(a, b):
            raise ValueError('categorical prediction changed')
        return 0.
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite archived or replayed prediction')
    return float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['session', 'perception-release', 'bundle', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--atol', type=float, default=1e-10)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve previous replay evidence')
    status = read(a.session / 'status.json')
    if status.get('status') != 'stopped':
        raise ValueError('stop the observer so all clip manifests and acknowledgments are sealed')
    context = read(a.session / 'review/context.json')['service_context']
    repo = Path(__file__).resolve().parents[3]
    for relative, digest in context['implementation_sha256'].items():
        path = (repo / relative).resolve()
        path.relative_to(repo)
        if sha256_file(path) != digest:
            raise ValueError('restore the recorded inference implementation: ' + relative)
    scorer = LiveGPScorer(a.perception_release, a.bundle, a.device)
    for name in ['perception_identity', 'bundle_manifest_sha256', 'torch', 'numpy', 'opencv',
                 'gpu', 'numerical_execution', 'python', 'scipy']:
        if scorer.context.get(name) != context.get(name):
            raise ValueError('recorded numerical environment differs: ' + name)
    files = {}
    original_bytes = 0
    for manifest in sorted((a.session / 'archive/events').glob('episode_*/frames.jsonl')):
        for row in lines(manifest):
            path = manifest.parent / row['image']
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row['sha256'] or len(data) != row['bytes']:
                raise ValueError('archived original JPEG changed')
            original_bytes += len(data)
            previous = files.get(row['source_id'])
            if previous and previous[1] != row['sha256']:
                raise ValueError('the same source ID changed between overlapping clips')
            files[row['source_id']] = (path, row['sha256'])
    anchors = lines(a.session / 'review/predictions.jsonl')
    commits = lines(a.session / 'review/acquisition_commits.jsonl')
    if not anchors:
        raise ValueError('no retained event anchor exists in this session')
    sid = a.session.name
    cursor = 0
    seen = {}
    maxima = dict(features=0., predictions=0., acquisition=0.)

    def commit(row):
        if row['failed']:
            return
        result = scorer.commit(row['source_id'], sid)
        if result != row['result']:
            raise ValueError('replayed planned-label acknowledgment changed')

    for anchor in anchors:
        expected = anchor['response']
        source_id = expected['source_id']
        if source_id not in seen:
            completed = datetime.fromisoformat(expected['completed_utc'])
            while cursor < len(commits) and datetime.fromisoformat(commits[cursor]['utc']) < completed:
                commit(commits[cursor]); cursor += 1
            if source_id not in files or files[source_id][1] != expected['rgb_sha256']:
                raise ValueError('a trigger anchor lacks its original received JPEG')
            actual = scorer.score(files[source_id][0].read_bytes(), source_id, sid)
            seen[source_id] = actual
        else:
            actual = seen[source_id]
        for key in ['rgb_sha256', 'pixel_sha256', 'ordered_features', 'perception_identity',
                    'bundle_manifest_sha256', 'marking_class_mask_png']:
            if actual[key] != expected[key]:
                raise ValueError('anchor replay identity/bytes changed: ' + key)
        maxima['features'] = max(maxima['features'], difference(actual['feature_vector'], expected['feature_vector']))
        if set(actual['prediction']) != set(expected['prediction']):
            raise ValueError('prediction fields differ')
        for key in actual['prediction']:
            maxima['predictions'] = max(maxima['predictions'], difference(actual['prediction'][key], expected['prediction'][key]))
        if set(actual['acquisition']) != set(expected['acquisition']):
            raise ValueError('acquisition fields differ')
        for key in actual['acquisition']:
            maxima['acquisition'] = max(maxima['acquisition'], difference(actual['acquisition'][key], expected['acquisition'][key]))
    while cursor < len(commits):
        commit(commits[cursor]); cursor += 1
    report = dict(version='event-anchor-exact-replay-1', verified=max(maxima.values()) <= a.atol,
        anchors=len(anchors), unique_scored_anchors=len(seen), acquisition_acknowledgments=len(commits),
        maximum_absolute_differences=maxima, absolute_tolerance=a.atol,
        archived_unique_original_frames=len(files), original_JPEG_bytes_verified=original_bytes,
        context_sha256=sha256_file(a.session / 'review/context.json'),
        predictions_sha256=sha256_file(a.session / 'review/predictions.jsonl'),
        commits_sha256=sha256_file(a.session / 'review/acquisition_commits.jsonl'),
        source_sha256=sha256_file(Path(__file__)), GT_used=False, predictive_mean_updated=False,
        all_idle_frames_replayed=False,
        scope='Exact inference and planned-label covariance replay of retained event anchors on the same numerical environment. Idle RGB was never written; no all-frame or operational accuracy claim.')
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)
    if not report['verified']:
        raise ValueError('event anchor numerical replay failed')


if __name__ == '__main__':
    main()

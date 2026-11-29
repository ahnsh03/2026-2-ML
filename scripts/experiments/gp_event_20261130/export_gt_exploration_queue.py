"""Plan GT annotation of retained event anchors without recording idle RGB.

Only original JPEGs that already belong to sealed review clips are referenced.
Conditional information is model-implied; labels are neither read nor invented.
This does not demonstrate an active-learning advantage over random annotation.
"""
from pathlib import Path
import argparse
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
import numpy as np
from common.bridge import sha256_file
from quality_estimation.event_runtime import event_runtime
from quality_estimation.label_acquisition import conditional_label_information
from quality_estimation.support_aware_review import SupportAwareReview


def greedy_information_order(ids, covariance, noise, budget):
    c = np.asarray(covariance, float)
    if (len(ids) != len(set(ids)) or c.shape != (len(ids), len(ids))
            or type(budget) is not int or not 1 <= budget <= min(16, len(ids))):
        raise ValueError('distinct anchors and a bounded label budget are required')
    # Validates symmetry, PSD, noise and finite values before choosing any point.
    conditional_label_information(c, noise)
    chosen, records = [], []
    for _ in range(budget):
        candidates = []
        for i in range(len(ids)):
            if i in chosen:
                continue
            take = chosen + [i]
            value = conditional_label_information(c[np.ix_(take, take)], noise)
            candidates.append((i, value))
        i, value = min(candidates, key=lambda row: (-row[1]['information_gain_nats'], ids[row[0]]))
        records.append(dict(index=i, **value))
        chosen.append(i)
    return records


def read(path):
    return json.loads(path.read_text())


def retained_candidates(sessions, runtime, data_root, columns):
    found, by_rgb = {}, {}
    for session in sessions:
        session = session.resolve()
        status = read(session / 'status.json')
        if status.get('status') != 'stopped' or status['idle_RGB_files_written'] != 0:
            raise ValueError('seal a genuinely event-only session before planning annotation')
        images = {}
        for manifest in sorted((session / 'archive/events').glob('episode_*/frames.jsonl')):
            for line in manifest.read_text().splitlines():
                row = json.loads(line)
                # Resolve/check only selected anchors; traversing every JPEG's
                # filesystem parents is costly on large external-drive clips.
                path = manifest.parent / row['image']
                if row['source_id'] in images and images[row['source_id']][1] != row['sha256']:
                    raise ValueError('overlapping clips changed a source-frame digest')
                images.setdefault(row['source_id'], (path, row['sha256']))
        for line in (session / 'review/predictions.jsonl').read_text().splitlines():
            response = json.loads(line)['response']
            if (response['perception_identity'] != runtime['perception_identity']
                    or response['bundle_manifest_sha256'] != runtime['bundle_manifest_sha256']
                    or response['uses_ground_truth'] or response['automatic_training_admission']):
                raise ValueError('anchor belongs to a different model or GT-bearing pipeline')
            sid = response['source_id']
            if sid not in images:
                raise ValueError('a retained trigger lacks original JPEG bytes')
            path, digest = images[sid]
            path = path.resolve()
            path.relative_to(session)
            if digest != response['rgb_sha256'] or sha256_file(path) != digest:
                raise ValueError('original anchor JPEG changed')
            order = response['ordered_features']
            vector = np.asarray(response['feature_vector'], float)
            if (len(order) != len(set(order)) or vector.shape != (len(order),)
                    or not np.isfinite(vector).all()):
                raise ValueError('invalid ordered anchor features')
            take = [order.index(c) for c in columns]
            item = dict(sample_id=sid, image=str(path.relative_to(data_root)),
                expected_sha256=dict(rgb=digest), quality_vector=vector[take].tolist(),
                estimated_iou=float(response['prediction']['estimated_iou']),
                predicted_review_utility=float(response['prediction']['review_score']))
            if sid in found and found[sid] != item:
                raise ValueError('repeated source ID changed bytes or features')
            if digest not in by_rgb:
                found[sid] = item
                by_rgb[digest] = sid
    return [found[k] for k in sorted(found)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sessions', type=Path, nargs='+', required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--budget', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve an existing GT annotation plan')
    runtime, paths = event_runtime(a.runtime)
    review = SupportAwareReview(paths['review_root'] / 'primary')
    candidates = retained_candidates(a.sessions, runtime, a.data_root.resolve(), review.quality_columns)
    x = np.asarray([r['quality_vector'] for r in candidates], float)
    covariance = review.model.posterior_covariance(x)
    noise = float(review.model.noise_variance * review.model.y_scale_[0] ** 2)
    ranked = greedy_information_order([r['sample_id'] for r in candidates], covariance, noise, a.budget)
    rows = []
    for rank, value in enumerate(ranked, 1):
        item = dict(candidates[value['index']])
        item.update(annotation_rank=rank, information_gain_nats=value['information_gain_nats'],
            conditional_latent_sd=math.sqrt(value['conditional_latent_variance']),
            planned_prior_labels=rank - 1, GT_available=False, automatic_training_admission=False)
        rows.append(item)
    a.output.mkdir(parents=True)
    manifest = a.output / 'annotation_queue.jsonl'
    manifest.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
    np.savez_compressed(a.output / 'candidate_quality_vectors.npz', X=x,
        sample_id=np.asarray([r['sample_id'] for r in candidates]),
        ordered_features=np.asarray(review.quality_columns), latent_covariance=covariance)
    summary = dict(version='retained-anchor-GT-plan-1', runtime=runtime['runtime_version'],
        perception_identity=runtime['perception_identity'], bundle_manifest_sha256=runtime['bundle_manifest_sha256'],
        candidate_unique_original_JPEGs=len(candidates), planned_GT_requests=len(rows),
        selected_conditional_information_nats=[r['information_gain_nats'] for r in rows],
        assumed_GP_residual_noise_variance_IoU_squared=noise,
        original_RGB_bytes_copied=0, new_RGB_recorded=0, GT_labels_observed=0,
        predictive_mean_updated=False, automatic_training_admission=False,
        source_manifest_sha256=sha256_file(manifest), source_sha256=sha256_file(Path(__file__)),
        candidate_quality_vectors_sha256=sha256_file(a.output / 'candidate_quality_vectors.npz'),
        source_prediction_ledgers_sha256=[sha256_file(s / 'review/predictions.jsonl') for s in a.sessions],
        scope='Only retained trigger anchors, not all clip frames or idle scenes. '
              'Greedy conditional covariance planning across sessions starts from the frozen fitted GP. '
              'No GT labels are assumed already observed. Exact GT join/annotation consistency QA is still required. '
              'Latest-Dev label-budget experiments did not establish an advantage over random annotation.')
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

"""Render actual RGB/GT/prediction illustrations from a frozen assessment.

Cases explain decisions, not prevalence. No fitting, threshold search or release
activation occurs here. Missing categories are reported rather than invented.
"""
from pathlib import Path
import argparse
import hashlib
import json

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.bridge import sha256_file
from quality_estimation.image_io import decoded_pixel_sha256
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_target_registry import targets_for_pack, normal_mask
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.support_aware_review import SupportAwareReview


def read(path):
    return json.loads(Path(path).read_text())


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['freeze', 'assessment', 'pack', 'schema', 'targets', 'dense', 'index',
                 'data-root', 'bundle', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve previous case figures')
    report = read(a.assessment / 'summary.json')
    freeze = read(a.freeze)
    if report['freeze_sha256'] != sha256_file(a.freeze):
        raise ValueError('assessment freeze changed')
    legacy_entry = read(freeze['candidates']['legacy']['recording_policy'])['entry_score']
    if ((a.assessment / '_SUCCESS').read_text().strip()
            != sha256_file(a.assessment / 'summary.json')):
        raise ValueError('completed assessment required')
    if (report['source_feature_pack_sha256'] != sha256_file(a.pack)
            or report['target_pack_sha256'] != sha256_file(a.targets)):
        raise ValueError('assessment inputs changed')
    m = SupportAwareReview(a.bundle)
    if sha256_file(m.root / 'bundle_manifest.json') != freeze['candidates']['primary']['bundle_manifest_sha256']:
        raise ValueError('case bundle differs from the frozen primary')
    d, dense, t = load(a.pack), load(a.dense), load(a.targets)
    dense_receipt = read(a.dense.with_suffix('.json'))
    feature_receipt = read(a.pack.with_suffix('.json'))
    if (dense_receipt['sha256'] != sha256_file(a.dense)
            or dense_receipt['index_sha256'] != sha256_file(a.index)
            or dense_receipt['perception_identity'] != m.identity):
        raise ValueError('dense mask pack changed')
    if (feature_receipt['sha256'] != sha256_file(a.pack)
            or feature_receipt['schema_sha256'] != sha256_file(a.schema)
            or feature_receipt['index_sha256'] != sha256_file(a.index)):
        raise ValueError('feature input/index/schema changed')
    validate_pack_perception(feature_receipt, m.identity,
                             'model_state_dict')
    for other in [dense, t]:
        for key in ['ids', 'input_pixel_sha256']:
            if not np.array_equal(d[key], other[key]):
                raise ValueError('RGB/GT case membership or input pixels differ')
    registry = read(a.index)
    if len(registry) != 1:
        raise ValueError('one explicit confirmation role required')
    rows = next(iter(registry.values()))['rows']
    if [r['sample_id'] for r in rows] != d['ids'].tolist():
        raise ValueError('case index differs')
    schema = read(a.schema)
    pred = m.predict(feature_matrix(d, schema, m.columns),
                     feature_matrix(d, schema, m.environment.columns))
    saved = load(a.assessment / 'primary_predictions.npz')
    for key in ['estimated_iou', 'review_score', 'effective_predicted_IoU_cutoff']:
        if not np.allclose(saved[key], pred[key], rtol=0, atol=1e-7):
            raise ValueError('figure predictions differ from the frozen assessment')
    target = targets_for_pack(t, freeze['primary_target'])
    normal = normal_mask(target)
    critical = target['error_targets'][:, [0, 2]].any(1)
    request = pred['review_score'] >= 1
    legacy = load(a.assessment / 'legacy_predictions.npz')['review_score']
    common = load(a.assessment / 'same_GP_global_predictions.npz')['review_score']
    dark = np.isin(d['hour'], [1, 3, 5, 17, 19, 23])
    categories = [
        ('dark_normal_request_removed', normal & dark & (legacy >= legacy_entry) & ~request),
        ('group_gain_over_common', normal & (common >= 1) & ~request),
        ('near_FN_recalled', target['near']['false_negative'] & request),
        ('near_FP_recalled', target['near']['false_positive'] & request),
        ('offroad_FP_recalled', target['error_targets'][:, 2].astype(bool) & request),
        ('remaining_critical_miss', critical & ~request),
    ]
    a.output.mkdir(parents=True)
    cases, unavailable = [], []
    for name, where in categories:
        ix = np.flatnonzero(where)
        if not len(ix):
            unavailable.append(name)
            continue
        valid = ix[np.isfinite(d['y'][ix])]
        if len(valid):
            i = int(valid[np.argmin(abs(d['y'][valid] - np.median(d['y'][valid])))])
        else:
            i = int(ix[0])
        row = rows[i]
        path = a.data_root / row['image']
        bgr = cv2.imread(str(path))
        if bgr is None or bgr.shape != (720, 1280, 3):
            raise ValueError('original fixed-camera RGB required')
        ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('RGB JPEG transform failed')
        rgb = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if decoded_pixel_sha256(rgb) != d['input_pixel_sha256'][i]:
            raise ValueError('illustration is not the actual assessed input')
        rgb = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        gt, nn = [np.unpackbits(dense[k][i]).reshape(360, 640).astype(bool)
                  for k in ['gt_bits', 'pred_bits']]
        gt_image, nn_image = [np.zeros((360, 640, 3), np.uint8) for _ in range(2)]
        gt_image[gt] = [250, 235, 70]
        nn_image[nn] = [80, 220, 255]
        overlay = rgb.copy()
        overlay[gt & ~nn] = [60, 255, 80]
        overlay[nn & ~gt] = [255, 60, 180]
        overlay[nn & gt] = [255, 230, 40]
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), dpi=170)
        for ax, im, title in zip(axes.flat,
                [rgb, gt_image, nn_image, overlay],
                ['Assessed RGB / JPEG90', 'Raw white + yellow Semantic GT',
                 'Frozen r3 prediction', 'Raw overlap: GT-only green / prediction-only magenta']):
            ax.imshow(im)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        fig.suptitle('%s | raw IoU %.3f | estimated %.3f | cut %.3f | group %d'
                     % (name.replace('_', ' '), d['y'][i], pred['estimated_iou'][i],
                        pred['effective_predicted_IoU_cutoff'][i], pred['environment_cluster'][i]), fontsize=11)
        fig.text(.02, .020,
                 'Selected illustration; not prevalence or human visibility truth. '
                 'Near FN=%s / FP=%s; request=%s (%s). GT pixels=%d; prediction=%d.'
                 % (target['near']['false_negative'][i], target['near']['false_positive'][i],
                    request[i], pred['review_request_basis'][i], gt.sum(), nn.sum()), fontsize=8)
        fig.subplots_adjust(left=.02, right=.98, bottom=.055, top=.90,
                            hspace=.15, wspace=.06)
        out = a.output / (name + '.png')
        fig.savefig(out)
        plt.close(fig)
        cases.append(dict(case=name, sample_id=str(d['ids'][i]),
            candidates_in_category=len(ix), group=int(pred['environment_cluster'][i]),
            capture_hour=int(d['hour'][i]), capture_weather=int(d['weather'][i]),
            raw_IoU=float(d['y'][i]) if np.isfinite(d['y'][i]) else None,
            estimated_IoU=float(pred['estimated_iou'][i]),
            applied_cutoff=float(pred['effective_predicted_IoU_cutoff'][i]),
            review_request=bool(request[i]), request_basis=str(pred['review_request_basis'][i]),
            raw_GT_pixels=int(gt.sum()), prediction_pixels=int(nn.sum()),
            original_RGB_sha256=sha256_file(path),
            input_pixel_sha256=str(d['input_pixel_sha256'][i]),
            raw_GT_mask_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),
            figure=out.name, figure_sha256=sha256_file(out)))
    result = dict(version='compact-frozen-case-figures-1', cases=cases,
        unavailable_categories=unavailable,
        source_sha256=sha256_file(Path(__file__)),
        assessment_sha256=sha256_file(a.assessment / 'summary.json'),
        feature_pack_sha256=sha256_file(a.pack), target_pack_sha256=sha256_file(a.targets),
        dense_pack_sha256=sha256_file(a.dense), index_sha256=sha256_file(a.index),
        bundle_manifest_sha256=sha256_file(m.root / 'bundle_manifest.json'),
        scope='Deterministic selected illustrations of frozen decisions; no threshold fitting, prevalence estimate, human visibility label or release activation.')
    (a.output / 'cases.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    m.verify_unchanged()
    print('FROZEN RGB/GT CASE FIGURES COMPLETE', len(cases), flush=True)


if __name__ == '__main__':
    main()

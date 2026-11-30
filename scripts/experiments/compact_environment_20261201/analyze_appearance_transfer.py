"""Post-confirmation appearance diagnostics, with no refitting or adoption.

Simulator tags describe the evaluation rows only. A cluster is an RGB
appearance group, not a weather/time classifier. Do not use these diagnostics
to claim an independently validated replacement threshold.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import spearmanr

from common.bridge import sha256_file
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_target_registry import targets_for_pack, normal_mask


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['assessment', 'features', 'targets', 'schema', 'environment', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve previous diagnostics')
    report = json.loads((a.assessment / 'summary.json').read_text())
    if ((a.assessment / '_SUCCESS').read_text().strip() != sha256_file(a.assessment / 'summary.json')
            or report['source_feature_pack_sha256'] != sha256_file(a.features)
            or report['target_pack_sha256'] != sha256_file(a.targets)):
        raise ValueError('completed assessment must bind these exact inputs')
    d, t = load(a.features), load(a.targets)
    pred = load(a.assessment / 'primary_predictions.npz')
    if any(not np.array_equal(d[k], t[k]) for k in ['ids', 'input_pixel_sha256', 'counts']):
        raise ValueError('target membership or evaluated pixels differ')
    if not np.array_equal(d['ids'], pred['ids']):
        raise ValueError('prediction order differs')
    env = CompactSceneEnvironment(a.environment)
    schema = json.loads(a.schema.read_text())
    e = env.predict(feature_matrix(d, schema, env.columns))
    for key in ['environment_cluster', 'environment_ood', 'compact_descriptors', 'appearance_bin']:
        if not np.array_equal(e[key], pred[key]):
            raise ValueError('offline environment differs from frozen assessment: ' + key)
    target = targets_for_pack(t, 'coherent_contrast02_band16_r1')
    normal = normal_mask(target)
    critical = target['error_targets'][:, [0, 2]].any(1)
    dark = np.isin(d['hour'], [1, 3, 5, 17, 19, 23])
    q, y = pred['estimated_iou'], d['y']

    def stats(take):
        valid = take & np.isfinite(y)
        ref = take & normal & np.isfinite(y)
        return dict(rows=int(take.sum()), normal_rows=int(ref.sum()),
            critical_rows=int((take & critical).sum()),
            dark_clock_rows=int((take & dark).sum()),
            OOD_rows=int((take & e['environment_ood']).sum()),
            raw_IoU_median=float(np.median(y[valid])) if valid.any() else None,
            predicted_IoU_median=float(np.median(q[valid])) if valid.any() else None,
            quality_MAE=float(np.abs(q[valid]-y[valid]).mean()) if valid.any() else None,
            proxy_normal_raw_IoU_q20=float(np.quantile(y[ref], .2)) if ref.any() else None,
            proxy_normal_predicted_IoU_q20=float(np.quantile(q[ref], .2)) if ref.any() else None)

    groups = []
    for g, label in enumerate(env.spec['appearance_labels']):
        take = e['environment_cluster'] == g
        groups.append(dict(group=g, label=label, overall=stats(take),
            by_site={str(s): stats(take & (d['site'] == s)) for s in np.unique(d['site'])},
            hour_counts={str(h): int((take & (d['hour'] == h)).sum()) for h in np.unique(d['hour'])},
            weather_counts={str(w): int((take & (d['weather'] == w)).sum()) for w in np.unique(d['weather'])}))
    correlations = []
    valid = np.isfinite(y)
    for j, name in enumerate(env.spec['descriptor_names']):
        x = e['compact_descriptors'][:, j]
        def corr(take):
            take = take & valid
            if take.sum() < 10 or np.ptp(x[take]) == 0 or np.ptp(y[take]) == 0:
                return None
            return float(spearmanr(x[take], y[take]).statistic)
        correlations.append(dict(descriptor=name, pooled_spearman_raw_IoU=corr(valid),
            by_site={str(s): corr(d['site'] == s) for s in np.unique(d['site'])}))
    a.output.mkdir(parents=True)
    result = dict(version='post-confirmation-appearance-audit-1',
        assessment_sha256=sha256_file(a.assessment / 'summary.json'),
        environment_manifest_sha256=sha256_file(a.environment / 'environment_manifest.json'),
        source_sha256=sha256_file(Path(__file__)), groups=groups,
        coarse_brightness_edges=env.spec['coarse_brightness_edges'],
        coarse_groups={str(g): stats(e['appearance_bin'] == g) for g in range(3)},
        by_hour={str(h): stats(d['hour'] == h) for h in np.unique(d['hour'])},
        descriptor_correlations=correlations, whole_image_IoU_only=True,
        fitting_performed=False, thresholds_changed=False, online_uses_tags=False,
        scope='Descriptive audit after frozen confirmation; correlated frames and four sites. '
              'Quantiles shown here are diagnostics, never newly adopted thresholds. '
              'Proxy-normal concerns near/offroad errors and can include far-only degradation; '
              'no human physical visibility ground truth. Correlation is not causation or classifier accuracy.')
    (a.output / 'appearance_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, field, title in zip(axes, ['hour_counts', 'weather_counts'],
            ['Clock tags / evaluation only', 'Weather tags / evaluation only']):
        keys = list(groups[0][field])
        values = np.array([[g[field][k] for k in keys] for g in groups])
        image = ax.imshow(values, aspect='auto', cmap='Blues', vmin=0)
        for row in range(len(groups)):
            for col in range(len(keys)):
                ax.text(col, row, str(values[row, col]), ha='center', va='center',
                    color='white' if values[row, col] > values.max()*.6 else 'black')
        ax.set_xticks(range(len(keys)), keys if field == 'hour_counts' else
            [['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy'][int(k)] for k in keys],
            rotation=25 if field == 'weather_counts' else 0)
        ax.set_yticks(range(len(groups)), [g['label'] for g in groups]);ax.set_title(title)
        fig.colorbar(image, ax=ax, label='Frames')
    fig.suptitle('Frozen RGB4 / K5 group membership on fresh 960 frames\n'
                 'Appearance groups overlap clock/weather; no simulator tags enter inference')
    fig.tight_layout();fig.savefig(a.output / '06_group_tag_overlap.png', dpi=135);plt.close(fig)
    print('APPEARANCE AUDIT COMPLETE', len(q), flush=True)


if __name__ == '__main__':
    main()

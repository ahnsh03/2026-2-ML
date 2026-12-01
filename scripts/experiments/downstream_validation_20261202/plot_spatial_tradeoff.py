"""Post-confirmation descriptive error audit; no adoption or selector changes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.bridge import sha256_file
from scripts.experiments.gp_event_20261130.choose_latest_perception import load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--study', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
P, D = a.study, a.output
assert not D.exists()
D.mkdir(parents=True)
read = lambda path: json.loads(Path(path).read_text())
report = read(P / 'reports/perception_confirmation_v1.json')
receipt = read(P / 'figures/site_conditions_v1/condition_table_receipt.json')
cells = list(csv.DictReader((P / 'figures/site_conditions_v1/all_models_heads_sites_weather_hour.csv').open()))
models = ['parent', 'ReplayOnlyCumulative', 'UniformRandom', 'LegacyGP',
          'CommonIoU', 'ClusterIoU', 'RGBBalancedRandom', 'RGBBalancedRisk']
labels = ['r3 parent', 'Replay only', 'Uniform random', 'Legacy GP',
          'Common cut', 'Cluster cuts', 'Balanced random', 'Balanced risk']
scores = {'parent': report['parent_condition']['primary_condition_macro_IoU']}
scores.update({r['arm']: r['condition']['primary_condition_macro_IoU'] for r in report['candidates']})
rows = []
far_diagnostics = {}
for model in models:
    component = receipt['whole_cohort_error_components'][model]
    assert component['frames'] == 2160 and component['near_GT_supported_frames'] == 2160
    rows.append(dict(model=model, equal_condition_lane_IoU=scores[model], **component))
    _, examples = load(P / 'confirmation/evaluations' / model)
    counts = np.asarray([r['region_counts'] for r in examples])[:, [4, 5]].sum(1)
    tp, fp, fn = counts.T
    far_diagnostics[model] = dict(
        GT_support_minimum_pixels=int((tp + fn).min()),
        recall_quantiles=np.quantile(tp / (tp + fn), [0, .1, .5, .9, 1]).tolist(),
        precision_quantiles=np.quantile(tp / np.maximum(tp + fp, 1), [0, .1, .5, .9, 1]).tolist())

selected = report['Dev_selected_arm']
delta = []
lookup = {(r['model'], r['site'], r['weather'], r['hour']): r for r in cells if r['head'] == 'lane'}
for (model, site, w, h), value in lookup.items():
    if model == selected:
        delta.append(float(value['mean_supported_frame_IoU']) -
                     float(lookup[('parent', site, w, h)]['mean_supported_frame_IoU']))
assert len(delta) == 432

fig, axes = plt.subplots(1, 2, figsize=(15, 5.7), gridspec_kw={'width_ratios': [1, 1.35]})
colors = ['#173c60', '#637686', '#078997', '#a5626b', '#bb945b', '#3582bf', '#459e7e', '#9467bd']
offsets = [(-10, 12), (6, -18), (-85, -20), (8, 5), (6, -28), (-95, 12), (-115, 12), (-100, 10)]
for row, label, color, offset in zip(rows, labels, colors, offsets):
    x = 100 * row['equal_condition_lane_IoU']
    y = 100 * row['near_error_frames'] / row['frames']
    axes[0].scatter(x, y, color=color, s=55)
    axes[0].annotate(label, (x, y), xytext=offset, textcoords='offset points', fontsize=8,
                     arrowprops=dict(arrowstyle='-', color=color, lw=.7))
axes[0].set_xlabel('Whole-image equal-condition lane IoU (%) / higher is better')
axes[0].set_ylabel('Supported near-error frames (%) / lower is better')
axes[0].set_title('Global quality and near-error mining differ')
axes[0].margins(x=.15, y=.22)
ix = np.arange(len(rows))
for shift, key, label, color in [(-.19, 'near_FN_frames', 'FN flag', '#4b85ac'),
                                (.19, 'near_FP_frames', 'FP flag', '#d69b4f')]:
    bars = axes[1].bar(ix + shift, [r[key] for r in rows], width=.36, label=label, color=color)
    axes[1].bar_label(bars, fontsize=8, padding=2)
axes[1].set_xticks(ix, labels, rotation=40, ha='right', fontsize=8)
axes[1].set_ylabel('Flagged frames / 2,160')
axes[1].set_title('Separate FN and FP counts; flags can overlap')
axes[1].legend(frameon=False)
fig.suptitle('Auxiliary spatial outcomes at the same 10,000-step checkpoint budget', fontsize=14)
fig.text(.5, .015,
    'Post-confirmation descriptive audit; the sealed Uniform-random NN choice is unchanged. Raw-GT flags are not human visibility or safety labels.\n'
    'Far-error flags are positive on all 2,160 frames for every arm: this binary target is saturated. Upper/bonnet FP flags rise from 41 to 74 in the selected child.',
    ha='center', fontsize=8)
fig.tight_layout(rect=(0, .11, 1, .94))
for ext in ['png', 'svg']:
    fig.savefig(D / ('13_spatial_tradeoff.' + ext), dpi=180, bbox_inches='tight')
plt.close(fig)
summary = dict(version='post-confirmation-spatial-tradeoff-1', created_utc=datetime.now(timezone.utc).isoformat(),
    posthoc_descriptive=True, adoption_unchanged=True, rows=rows, far_band=far_diagnostics,
    selected_site_weather_hour_delta=dict(cells=432, negative_cells=sum(v < 0 for v in delta),
        minimum=float(min(delta)), maximum=float(max(delta))),
    source_NN_assessment_sha256=sha256_file(P / 'reports/perception_confirmation_v1.json'),
    source_condition_table_sha256=receipt['table_sha256'],
    error_target_definition_sha256=receipt['error_target_definition_sha256'],
    source_sha256=sha256_file(Path(__file__)),
    scope='One seed and three fixed same-map segments. Auxiliary raw-Semantic FN/FP outcomes do not replace the predeclared whole-IoU selection claim. '
          'All near GT supports exceed50pixels. Precision and recall below.8 define the frozen supported flags; FN/FP are not additive. '
          'The far binary target is saturated on this cohort; no post-test target change or new NN selection is performed.')
(D / 'spatial_tradeoff.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
print('SPATIAL AUDIT COMPLETE', summary['selected_site_weather_hour_delta'], flush=True)

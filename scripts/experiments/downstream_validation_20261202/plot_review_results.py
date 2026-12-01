"""Descriptive GP/RF figures and same-budget GT-oracle headroom; no gate changes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, math, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quality_estimation.review_targets import support_aware_targets
from scripts.experiments.final_cycle_20261129.select_review import metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--study', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
P, D = a.study, a.output
read = lambda path: json.loads(Path(path).read_text())
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert not D.exists()
D.mkdir(parents=True)
report = read(P/'reports/version_matched_review_v1/summary.json')
inputs = read(P/'protocol/review_assessment_inputs_v1.json')
rows = []
for candidate in inputs['candidates']:
    name = candidate['name']
    result = report['results'][name]
    with np.load(candidate['pack']) as pack:
        data = {k: pack[k].copy() for k in ['ids', 'site', 'hour', 'weather']}
        target = support_aware_targets(pack['counts'])
    windows = [np.arange(i, min(len(data['ids']), i+100)) for i in range(0, len(data['ids']), 100)]
    # Oracle has the same ceiling-rounded per-window slots as the frozen policy.
    selected = np.concatenate([w[np.argsort(-target['review_utility'][w], kind='stable')[:math.ceil(len(w)*.1)]] for w in windows])
    oracle = metrics(selected, data, target)
    prediction_path=P/'reports/version_matched_review_v1'/(name+'_predictions.npz')
    with np.load(prediction_path)as prediction:
        assert prediction['ids'].tolist()==data['ids'].tolist()
        width=prediction['interval90_upper']-prediction['interval90_lower']
    valid=np.isfinite(target['whole_frame_iou'])&(target['whole_gt_pixels']>=50)
    width_macro=float(np.mean([width[valid&(data['site']==s)].mean()for s in np.unique(data['site'])]))
    normal=~target['error_targets'].any(1)
    critical=target['error_targets'][:,[0,2]].any(1)
    environment=json.loads(json.dumps(result['by_environment']))
    for key in ['weather','hour']:
        for value,entry in environment[key].items():
            mask=data[key]==int(value)
            entry.update(point_normal_rows=int((mask&normal).sum()),point_critical_rows=int((mask&critical).sum()))
    observed = result['review']['utility_recall']
    ceiling = oracle['utility_recall']
    random = result['random100_weighted_recall_mean']
    rows.append(dict(name=name, quality_columns=result['quality_columns'], error_columns=result['error_columns'],
        quality_condition_macro_MAE=result['quality_weather_hour_macro_MAE'],
        quality_road_macro_MAE=result['quality_road_macro_MAE'],
        interval90_road_macro_coverage=result['interval90_road_macro_coverage'],
        interval90_road_macro_mean_width=width_macro,
        weighted_error_recall=observed, random100_mean=random,
        oracle_weighted_error_recall=ceiling,
        observed_over_random=observed/random if random else None,
        oracle_over_random=ceiling/random if random else None,
        fraction_of_oracle_headroom=(observed-random)/(ceiling-random) if ceiling is not None and random is not None and ceiling>random else None,
        quality_supported_frames=int(sum(v['rows'] for v in result['by_site'].values())),
        review_slots=int(len(selected)), total_frames=len(data['ids']),
        frozen_gates=result['gates'], point_event=result['point_event'],
        by_environment=environment, uncertainty=result['uncertainty'],
        raw_GT_proxy_populations=dict(normal_rows=int(normal.sum()),critical_rows=int(critical.sum()),error_target_rows={key:int(target['error_targets'][:,i].sum())for i,key in enumerate(target['target_names'])}),
        source_predictions_sha256=sha(prediction_path),
        perception_identity=result['perception_identity'], bundle_manifest_sha256=result['bundle_manifest_sha256']))

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
colors = ['#173f63', '#8c99a5', '#008f88', '#c0a65e'][:len(rows)]
display_names={'current_GP':'r3 GP','current_RF':'r3 RF','selected_GP':'r4 GP','selected_RF':'r4 RF'}
labels = [display_names[r['name']]+f"\nQ{r['quality_columns']} / E{r['error_columns']}" for r in rows]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
x = np.arange(len(rows))
b = axes[0].bar(x, [r['quality_condition_macro_MAE'] for r in rows], color=colors)
axes[0].bar_label(b, fmt='%.4f', padding=3)
axes[0].set_ylabel('Absolute IoU error (lower is better)')
axes[0].set_title('Equal weather-hour-site quality MAE')
for i, r in enumerate(rows):
    axes[1].bar(i-.22, 100*r['random100_mean'], width=.22, color='#abb4bd', label='Random100 mean' if i==0 else None)
    axes[1].bar(i, 100*r['weighted_error_recall'], width=.22, color=colors[i], label='Model selection' if i==0 else None)
    axes[1].bar(i+.22, 100*r['oracle_weighted_error_recall'], width=.22, color='#e1c48a', label='GT oracle ceiling' if i==0 else None)
axes[1].set_ylabel('Weighted error recall (%)')
axes[1].set_title('Same windowed 10% review slots')
axes[1].legend(frameon=False, fontsize=8)
b = axes[2].bar(x, [r['interval90_road_macro_coverage'] for r in rows], color=colors)
axes[2].bar_label(b,labels=[f"{r['interval90_road_macro_coverage']:.3f}\nwidth {r['interval90_road_macro_mean_width']:.3f}"for r in rows],padding=3,fontsize=8)
axes[2].axhline(.9, color='#444', ls='--', label='Nominal 90%')
axes[2].set_ylim(0, 1.18)
axes[2].set_title('Interval coverage / mean IoU width')
axes[2].legend(frameon=True, facecolor='white', framealpha=.9, fontsize=8, loc='lower left')
for ax in axes:
    ax.set_xticks(x, labels, rotation=20, ha='right')
fig.text(.5, .01, 'Q/E: quality/error input widths. Error views are Dev-selected per family; unequal widths are not an algorithm-only comparison.\nA descriptive GT oracle never changes the frozen 1.5×random gate. Parent/child targets differ; recall is not precision or live recording rate.', ha='center', fontsize=8)
fig.tight_layout(rect=(0,.11,1,1))
for ext in ['png','svg']:
    fig.savefig(D/('09_GP_RF_quality_and_review.'+ext), dpi=180, bbox_inches='tight')
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(13,4.5))
for r,c in zip(rows,colors):
    m=report['results'][r['name']]['quality_weather_hour_MAE']
    axes[0].plot(range(24), [np.mean([m[f'{w}:{h}'] for w in range(6) if m[f'{w}:{h}'] is not None]) for h in range(24)], 'o-', markersize=3, c=c, label=display_names[r['name']])
    point=r['point_event']
    if point['normal_request_rate'] is not None:
        hours=r['by_environment']['hour']
        axes[1].plot(range(24), [hours[str(h)]['point_normal_request_rate'] for h in range(24)], 'o-', markersize=3, c=c, label=display_names[r['name']])
if not axes[1].lines:
    axes[1].text(.5,.5,'Not estimable\n0 joint-proxy-normal frames\nFar error flags: 2,160 / 2,160',transform=axes[1].transAxes,ha='center',va='center',fontsize=13,bbox=dict(facecolor='#f0f3f6',edgecolor='none',pad=15))
axes[0].set_ylabel('Absolute IoU error')
axes[0].set_title('Quality MAE: each hour averages 6 weather states')
axes[1].set_ylabel('Pointwise request fraction')
axes[1].set_title('No-supported-error proxy; GP operational entry only')
for ax in axes:
    ax.set_xlabel('Simulator hour')
    ax.set_xticks(range(0,24,2))
    if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,fontsize=8)
fig.text(.5,.01,'Raw-GT proxy normality does not establish physical visibility or safety. Pointwise requests exclude clip hysteresis and buffers.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,1))
for ext in ['png','svg']:
    fig.savefig(D/('10_quality_and_requests_by_hour.'+ext),dpi=180,bbox_inches='tight')
plt.close(fig)
payload=dict(version='review-comparison-and-oracle-headroom-1',created_utc=datetime.now(timezone.utc).isoformat(),rows=rows,
    gate_changed=False,source_assessment_sha256=sha(P/'reports/version_matched_review_v1/summary.json'),renderer_sha256=sha(__file__),
    scope='Descriptive postconfirmation diagnostics. Same2160 frames, window100 and ceiling-rounded10% slots. Oracle maximizes pooled supported-error utility in each fixed window, ignoring policy-reserved random-audit slots and other ranking constraints; it is not an achievable learned-selector score, human value or road-macro recall. No ranking, thresholds, features, checkpoints or adoption gates are tuned with these results.')
(D/'review_comparison.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
print('REVIEW FIGURES',D)

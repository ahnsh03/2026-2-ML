"""Safe aggregate figures/tables for every completed declared comparison."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, csv, json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    P, O = args.study, args.output
    if O.exists():
        raise ValueError('Preserve the previous rendering')
    read = lambda p: json.loads(Path(p).read_text())
    rows = lambda p: [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report = read(P / 'reports/fresh_assessment_complete_v1.json')
    secondary = read(P / 'reports/weak_weather_secondary_complete_v1.json')
    quality = read(P / 'reports/fresh_original_GP_quality_v1.json')
    O.mkdir(parents=True)
    (O / 'figures').mkdir()
    (O / 'tables').mkdir()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'svg.fonttype': 'none'})
    def figure(fig, name):
        notes = [text for text in fig.texts if text.get_position()[1] < .1]
        if notes:
            fig.subplots_adjust(bottom=.25)
            for text in notes:
                text.set_position((.5, .015))
                text.set_verticalalignment('bottom')
        for extension in ['svg', 'png']:
            fig.savefig(O / 'figures' / (name + '.' + extension), dpi=180, bbox_inches='tight')
        plt.close(fig)
    def table(name, data):
        keys = list(dict.fromkeys(k for row in data for k in row))
        with (O / 'tables' / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader(); writer.writerows(data)
    selected = report['selected_policy']
    policy, budget = selected['arm'], selected['budget']
    replicates = report.get('actual_replicates', 3)
    advanced = report.get('advanced_from_Dev', True)
    lookup = {r['name']: r for r in report['models']}
    colours = dict(UniformRandom='#7a8995', GPQuality='#317eaa',
                   RGBBalancedRandom='#d09b47', GPBalanced='#168c85')
    names = dict(UniformRandom='Pool uniform', GPQuality='GP whole-quality',
                 RGBBalancedRandom='RGB balanced random', GPBalanced='RGB balanced GP')
    data = []
    for r in report['models']:
        c = r['condition']
        data.append(dict(model=r['name'], condition_equal_IoU=c['primary_condition_macro_IoU'],
                         near_error_macro=c['near_supported_error_condition_macro'],
                         bottom_decile_IoU=c['bottom_decile_condition_mean'],
                         all_cells_supported=c['all_planned_site_cells_supported']))
    table('all_v6_endpoints.csv', data)
    fig, ax = plt.subplots(figsize=(8.7, 4.7))
    for arm in names:
        y = [lookup[f'{arm}_b{n}_r0']['condition']['primary_condition_macro_IoU'] for n in [512, 2048]]
        ax.plot([512, 2048], y, 'o-', color=colours[arm], label=names[arm])
    ax.axhline(lookup['parent']['condition']['primary_condition_macro_IoU'], color='#334a62', ls='--', label='Original v6')
    ax.set(xlabel='Additional masks admitted per cycle (existing GP setup excluded)',
           ylabel='Equal-condition whole-frame lane IoU', xticks=[512, 2048], ylim=(0, 1),
           title='Original-v6 budget comparison: all first-seed endpoints')
    ax.legend(frameon=False, fontsize=9, ncol=2)
    if not advanced:
        ax.text(.02, .02, 'GP comparison did not advance from Dev; descriptive endpoints', transform=ax.transAxes, fontsize=8, color='#9b403b')
    fig.text(.5, -.015, 'Exploratory curves: seed0 only. One policy/budget was sealed on Dev before confirmation.\n'
             'Shared 10k updates, batch8, 26,001 original images available for replay; three parked poses, 6 weather × 24 hours.', ha='center', fontsize=8)
    figure(fig, '01_original_v6_budget_curves')
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    labels, effects, low, high = [], [], [], []
    for r in report['primary_contrasts']:
        labels.append('All conditions vs ' + names[r['control']])
        effects.append(r['mean_condition_IoU_delta'] * 100)
        lo, hi = r['crossed_seed_weather_hour_bootstrap95']
        low.append(lo * 100); high.append(hi * 100)
    for r in secondary['contrasts']:
        labels.append('Preset weak weather vs ' + names[r['control']])
        effects.append(r['mean_target_IoU_gain'] * 100)
        lo, hi = r['crossed_seed_weather_hour_bootstrap95']; low.append(lo * 100); high.append(hi * 100)
    y = np.arange(len(labels))
    for i, (effect, lo, hi) in enumerate(zip(effects, low, high)):
        ax.plot([lo, hi], [i, i], color='#168c85', lw=2)
        ax.scatter([effect], [i], color='#168c85', s=35)
    ax.axvline(0, color='#526578', lw=1)
    ax.set(yticks=y, yticklabels=labels, xlabel='GP minus matched control (IoU percentage points)',
           title=f'Dev-sealed {policy}, {budget} additional masks; {replicates} paired replicate(s)')
    fig.text(.5, -.015, f'Completed paired replicates: {replicates}; conditional hour/seed intervals, fixed sites.\n'
             'Dev-futility stop means descriptive endpoints only; no primary efficacy claim.' if not advanced else 'Preset weak-weather analysis cannot replace a failed whole-grid primary claim.', ha='center', fontsize=8)
    figure(fig, '02_selected_contrasts')
    control = 'UniformRandom'
    gp = np.array([[np.mean([lookup[f'{policy}_b{budget}_r{rep}']['condition']['by_weather_hour'][f'{w}:{h}']
                            for rep in range(replicates)]) for h in range(24)] for w in range(6)])
    uni = np.array([[np.mean([lookup[f'{control}_b{budget}_r{rep}']['condition']['by_weather_hour'][f'{w}:{h}']
                             for rep in range(replicates)]) for h in range(24)] for w in range(6)])
    weather = ['Sunny', 'Cloudy', 'Foggy', 'Storm*', 'Rainy*', 'Snowy']
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 5.6), constrained_layout=True)
    im = axes[0].imshow(gp, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    axes[0].set_title('Selected GP-curated NN: equal-condition IoU')
    fig.colorbar(im, ax=axes[0], label='IoU', fraction=.025)
    limit = max(float(np.abs(gp-uni).max()), .005)
    im = axes[1].imshow(gp-uni, vmin=-limit, vmax=limit, cmap='RdBu', aspect='auto')
    axes[1].set_title('Difference from same-budget uniform (all weather/hour cells retained)')
    fig.colorbar(im, ax=axes[1], label='IoU difference', fraction=.025)
    for ax in axes:
        ax.set(yticks=range(6), yticklabels=weather, xticks=range(24), xlabel='Simulator hour')
    fig.suptitle('*Storm/Rainy were preset from parent Dev; no favorable-condition selection', fontsize=11)
    figure(fig, '03_selected_weather_hour')
    qpred = rows(P / 'confirmation/frozen_original_GP/predictions.jsonl')
    parent = rows(P / 'confirmation/models/parent/per_frame.jsonl')
    assert [r['sample_id'] for r in parent] == [r['sample_id'] for r in qpred]
    assert [r['pixel_sha256'] for r in parent] == [r['pixel_sha256'] for r in qpred]
    actual = np.array([r['counts']['lane'][0] / sum(r['counts']['lane']) for r in parent])
    predicted = np.array([r['estimated_iou'] for r in qpred])
    fig, ax = plt.subplots(figsize=(5.7, 5.4))
    for w, colour in enumerate(['#d0a23f', '#8198ab', '#b2c5be', '#666a9c', '#398c9e', '#bba9bc']):
        ix = np.array([r['weather'] == w for r in parent])
        ax.scatter(actual[ix], predicted[ix], s=13, alpha=.55, color=colour, label=weather[w].strip('*'))
    ax.plot([0, 1], [0, 1], '--', color='#344b62')
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Actual original-v6 lane IoU', ylabel='Frozen GP estimate',
           title=f'Original v6 / GP (28 features), new 432-frame check\nMAE {quality["MAE"]:.4f}; rank correlation {quality["rank_correlation"]:.3f}')
    ax.legend(frameon=False, fontsize=8)
    figure(fig, '04_frozen_original_GP_quality')
    studies = [('v6', P / 'confirmation/models')]
    rare_path = P / 'rare_condition/reports/comparison_complete_v1.json'
    r3_path = P / 'r3_quality_objective/reports/comparison_complete_v1.json'
    supplements = {}
    if rare_path.exists():
        rare = read(rare_path); supplements['rare_condition'] = rare
        studies.append(('rare_stress', P / 'rare_condition/confirmation'))
        paired = rare['target_paired_seed_gains']
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
        for rep in range(3):
            records = {r['name']: r['condition'] for r in rare['models']}
            values = [np.mean([records[f'{a}_r{rep}']['by_weather'][str(w)] for w in [3, 4]])
                      for a in ['RareUniform', 'RareGPQuality']]
            axes[0].plot([0, 1], values, 'o-', alpha=.8, label=f'Paired replicate {rep+1}')
        axes[0].set(xticks=[0, 1], xticklabels=['Uniform', 'GP quality'], ylim=(0, 1),
                    ylabel='Preset Storm/Rainy condition-macro IoU', title='All three paired replicates')
        axes[0].legend(frameon=False)
        delta = np.array(rare['weather_macro_deltas']) * 100
        axes[1].bar(np.arange(6), delta, color=['#168c85' if v >= 0 else '#c4706a' for v in delta])
        axes[1].axhline(0, color='#344b62', lw=.8)
        axes[1].set(xticks=np.arange(6), xticklabels=weather, ylabel='GP minus uniform (IoU pp)', title='Every weather marginal')
        axes[1].tick_params(axis='x', rotation=35)
        fig.suptitle('Controlled 90:10 condition mixture, 128 additional masks', fontsize=12)
        fig.text(.5, -.06, 'Separate batch 2 / 8k-update regime, same settings within each pair.\n'
                 'Controlled prevalence, not natural driving or a rarity-only causal ablation.', ha='center', fontsize=8)
        fig.tight_layout()
        figure(fig, '05_rare_condition_stress')
    if r3_path.exists():
        r3 = read(r3_path); supplements['r3_quality_objective'] = r3
        studies.append(('r3_objective', P / 'r3_quality_objective/confirmation'))
        fig, ax = plt.subplots(figsize=(7.2, 4.3))
        for i, rec in enumerate(r3['contrasts']):
            lo, hi = rec['fixed_site_weather_stratified_hour_bootstrap95']
            ax.plot([100*lo, 100*hi], [i, i], color='#317eaa', lw=2)
            ax.scatter([100*rec['condition_macro_delta']], [i], color='#317eaa')
        ax.axvline(0, color='#344b62')
        ax.set(yticks=range(len(r3['contrasts'])), yticklabels=[f'Seed{i+1}' for i in range(len(r3['contrasts']))],
               xlabel='Pure-quality GP minus same-r3 uniform (IoU pp)', title='Additional r3 objective-alignment comparison')
        fig.text(.5, -.015, 'Fixed 2,560-label bank; exact 10k prefix of the old 30k learning-rate schedule.\n'
                 '97.7% overlap with old common-cut admissions; limited seeds, not universal superiority.', ha='center', fontsize=8)
        figure(fig, '06_r3_objective_alignment')
    spatial_path = P / 'spatial_confirmation/reports/comparison_complete_v1.json'
    if spatial_path.exists():
        spatial = read(spatial_path); supplements['spatial_confirmation'] = spatial
        studies.append(('prior_spatial', P / 'spatial_confirmation/models'))
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5))
        for i, name in enumerate(['Uniform', 'GPUtility']):
            r = spatial[name]
            axes[0].bar(i, r['near_F1_condition_macro'], color=['#7a8995', '#168c85'][i])
            for j, key in enumerate(['near_FN_frames', 'near_FP_frames', 'near_error_frames']):
                axes[1].bar(j + (i-.5)*.36, r[key], width=.34, color=['#7a8995', '#168c85'][i], label=name if j==0 else None)
        axes[0].set(xticks=[0, 1], xticklabels=['Uniform', 'GP utility'], ylim=(0, 1), ylabel='Near-road F1', title='Frozen near-road continuous target')
        axes[1].set(xticks=range(3), xticklabels=['FN', 'FP', 'FN or FP'], ylabel='Supported error frames /432', title='Binary 0.8 recall/precision definition')
        axes[1].legend(frameon=False)
        fig.suptitle('New spatial check: small gains below the preset effect gates' if not spatial['spatial_advantage_claim_passes'] else 'New spatial check: preset effect gates passed')
        fig.text(.5, -.03, 'One fixed optimizer seed, identical original-r3 descendants, new parked poses.\n'
                 'F1 gain, binary error counts and whole-image IoU are separate outcomes; FN/FP overlap.', ha='center', fontsize=8)
        fig.tight_layout(); figure(fig, '07_prior_spatial_confirmation')
    headroom_path = P / 'headroom_coverage/reports/comparison_complete_v1.json'
    if headroom_path.exists():
        headroom = read(headroom_path); supplements['headroom_coverage'] = headroom
        studies.append(('headroom_pilot', P / 'headroom_coverage/confirmation'))
        fig, ax = plt.subplots(figsize=(7, 4.3))
        records = headroom['models']
        ax.bar([0, 1], [r['condition']['primary_condition_macro_IoU'] for r in records], color=['#7a8995', '#168c85'])
        ax.set(xticks=[0, 1], xticklabels=['Pool uniform', 'GP headroom + coverage'], ylim=(0, 1), ylabel='Equal-condition lane IoU', title='Additional 128-mask exploratory pilot')
        fig.text(.5, -.01, 'One paired seed, batch 2 / 8k updates. Combined heuristic without component ablations;\n'
                 'not multi-seed confirmation or evidence of universal annotation efficiency.', ha='center', fontsize=8)
        figure(fig, '08_headroom_coverage_pilot')
    import shutil
    diagnostic = P / 'admission_diagnostics_v1'
    if diagnostic.exists():
        for name in ['bank_diagnostics.csv', 'bank_condition_histograms.csv']:
            shutil.copyfile(diagnostic/name, O/'tables'/name)
    all_cells = []
    for family, root in studies:
        for model in sorted(root.iterdir()):
            file = model / 'per_frame.jsonl'
            if not file.exists(): continue
            records = rows(file)
            for head in ['lane', 'drivable', 'white', 'yellow', 'stopline']:
                for w in range(6):
                    for h in range(24):
                        cell = [r for r in records if r['weather'] == w and r['hour'] == h]
                        counts = np.array([r['counts'][head] for r in cell], dtype=np.int64)
                        union = counts.sum(1); gt = counts[:,0]+counts[:,2]
                        supported = gt >= 50
                        values = np.divide(counts[:,0], union, out=np.zeros(len(cell), float), where=union>0)
                        pooled = counts.sum(0)
                        all_cells.append(dict(study=family, model=model.name, head=head, weather=w, hour=h,
                            frames=len(cell), GT_supported_frames=int(supported.sum()),
                            GT_supported_mean_IoU=float(values[supported].mean()) if supported.any() else None,
                            pooled_pixel_IoU=float(pooled[0]/pooled.sum()) if pooled.sum() else None,
                            tp=int(pooled[0]), fp=int(pooled[1]), fn=int(pooled[2]),
                            predicted_on_empty_GT_frames=int(((gt==0)&(counts[:,0]+counts[:,1]>0)).sum())))
    table('all_studies_heads_weather_hour.csv', all_cells)
    safe = dict(version='early-stage-plot-and-table-export-1', utc=datetime.now(timezone.utc).isoformat(),
                primary_claim_passes=report['GP_retraining_efficiency_claim_passes'],
                weak_weather_secondary_passes=secondary['targeted_recovery_claim_passes'],
                actual_replicates=replicates,advanced_from_Dev=advanced,
                chosen_policy=policy, additional_budget=budget, model_rows=len(data),
                full_head_condition_rows=len(all_cells), quality_MAE=quality['MAE'],
                rare_condition_available='rare_condition' in supplements,
                r3_probe_available='r3_quality_objective' in supplements,
                spatial_confirmation_available='spatial_confirmation' in supplements,
                headroom_pilot_available='headroom_coverage' in supplements,
                source_report_sha256=sha(P/'reports/fresh_assessment_complete_v1.json'),
                source_renderer_sha256=sha(Path(__file__)),
                scope='Figures are descriptive exports of frozen results; no metric, policy, seed or condition is chosen here.')
    (O/'export_receipt.json').write_text(json.dumps(safe, indent=2)+'\n')
    print(json.dumps(safe), flush=True)


if __name__ == '__main__':
    main()

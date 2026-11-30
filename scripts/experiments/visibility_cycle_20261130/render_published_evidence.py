"""Rebuild aggregate visibility-review figures without private data or models."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True,
                        help='Published visibility_policy_20261130 directory')
    parser.add_argument('--output', type=Path, required=True,
                        help='New directory; existing figures are never overwritten')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('preserve previous figures; provide a new output directory')
    names = ['evidence.json', 'final_geography_assessment.json',
             'final_environment_audit.json', 'target_sensitivity.json']
    sources = {name: json.loads((args.evidence / name).read_text()) for name in names}
    evidence = sources['evidence.json']
    report = sources['final_geography_assessment.json']
    if (evidence['version'] != 'visibility-policy-final-evidence-1'
            or report['quality_location_geography_passed'] is not True
            or evidence['final_selected_offline_candidate'] is not None
            or report['selected_offline_candidate'] is not None):
        raise ValueError('this renderer describes the published non-adoption study')
    final = next(c for c in evidence['cohorts'] if c['cohort'] == 'geometry_confirmation_v1')
    if final['source_assessment_sha256'] != digest(args.evidence / names[1]):
        raise ValueError('published assessment bytes differ from the evidence record')

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True)
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14,
                         'savefig.facecolor': 'white'})
    policies = ['uniform_predicted_IoU_07_control', 'legacy', 'same_GP_global', 'primary']
    labels = ['IoU rank', 'Current GP', 'GP + FP\ncommon', 'GP + FP\ne-means']
    colors = ['#8c98a9', '#304465', '#27917c', '#df8b30']
    results = report['results']
    overall = results['legacy']['fixed_budget']['overall']
    errors, budget = overall['critical_errors'], overall['selected']
    if any(results[name]['fixed_budget']['overall']['selected'] != budget for name in policies):
        raise ValueError('a common selection budget is required')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout='constrained')
    values = [round(results[name]['fixed_budget']['overall']['critical_recall'] * errors)
              for name in policies]
    bars = axes[0].bar(range(4), values, color=colors)
    axes[0].set_xticks(range(4), labels, fontsize=11)
    axes[0].set_ylabel(f'Critical proxy-positive images recovered /{errors}')
    axes[0].set_ylim(0, errors * 1.15)
    axes[0].axhline(errors, ls='--', color='#bbb')
    axes[0].set_title(f'Same {budget} selected images from {report["rows"]}')
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + .4,
                     f'{value}/{errors}', ha='center')
    x, width = np.arange(3), .19
    groups = ['night', 'day', 'junction']
    for j, name in enumerate(policies):
        rates = [results[name]['fixed_budget'][g]['normal_false_request_rate'] * 100
                 for g in groups]
        axes[1].bar(x + (j - 1.5) * width, rates, width, color=colors[j],
                    label=labels[j].replace('\n', ' '))
    group_labels = [f'{label} (n={results["legacy"]["fixed_budget"][g]["review_normals"]})'
                    for label, g in zip(['Night', 'Day', 'All approaches'], groups)]
    axes[1].set_xticks(x, group_labels, fontsize=10)
    axes[1].set_ylim(0, 12)
    axes[1].set_ylabel('Selected / proxy-negative images (%)')
    axes[1].set_title('Normal selection at the same queue budget')
    axes[1].legend(fontsize=10)
    fp = report['offline_decisions']['primary']['type_counts']['false_positive']
    fig.suptitle('No additional selection gain from component/environment policies\n'
                 f'Near-FP support only {fp}; the frozen support and gain gates did not pass.',
                 fontsize=15)
    for extension in ['png', 'svg']:
        fig.savefig(args.output / ('01_fixed_budget_decision.' + extension), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    for name, label, color in [(policies[0], 'Estimated IoU <0.7', colors[0]),
                               ('legacy', 'Current GP review entry', colors[1])]:
        metrics = results[name]['pointwise']
        rate = metrics['overall']['normal_false_request_rate'] * 100
        recall = metrics['overall']['critical_recall'] * 100
        ax.scatter(rate, recall, s=130, color=color, label=label)
        annotation = (f'{metrics["overall"]["selected"]} requests; '
                      f'{round(recall * errors / 100)}/{errors} proxy-positive\n'
                      f'Night normal request rate: '
                      f'{metrics["night"]["normal_false_request_rate"] * 100:.2f}%')
        ax.annotate(annotation, (rate, recall), xytext=(10, -40 if recall > 99 else 12),
                    textcoords='offset points', fontsize=11)
    ax.set(xlim=(0, 12), ylim=(85, 103), xlabel='Pointwise normal request rate (%)',
           ylabel='Pointwise proxy-positive recall (%)',
           title='Different request counts: lower false requests also miss some positives')
    ax.legend(loc='lower right')
    fig.suptitle('Operating tradeoff, not a same-budget ranking comparison\n'
                 'Pointwise rates are not measured native event-clip rates.', fontsize=14)
    for extension in ['png', 'svg']:
        fig.savefig(args.output / ('02_pointwise_tradeoff.' + extension), dpi=170)
    plt.close(fig)

    environment = sources['final_environment_audit.json']['environment']
    clusters = environment['clusters']
    fig, axes = plt.subplots(1, 3, figsize=(18, 8), layout='constrained',
                             gridspec_kw={'width_ratios': [1.3, 1, 1.1]})
    for ax, field, keys, titles, title in [
        (axes[0], 'weather_counts', range(6),
         ['Sunny', 'Cloudy', 'Foggy', 'Storm', 'Rainy', 'Snowy'], 'Recorded weather'),
        (axes[1], 'hour_counts', [5, 7, 13, 21],
         ['05:00', '07:00', '13:00', '21:00'], 'Recorded time'),
    ]:
        counts = np.array([[g[field].get(str(k), 0) for k in keys] for g in clusters])
        total = counts.sum(1, keepdims=True)
        fractions = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
        ax.imshow(fractions, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set_xticks(range(len(titles)), titles, rotation=35, ha='right')
        ax.set_yticks(range(len(clusters)), [f'C{g["cluster"]:02d} (n={g["rows"]})' for g in clusters])
        ax.set_title(title + ' / RGB cluster')
        for i, j in zip(*np.nonzero(counts)):
            ax.text(j, i, str(counts[i, j]), ha='center', va='center', fontsize=10,
                    color='white' if fractions[i, j] > .55 else 'black')
    references = [g['frozen_FP_reference']['entry_score'] for g in clusters]
    eligible = [g['frozen_FP_reference']['eligible'] for g in clusters]
    axes[2].barh(range(len(clusters)), references,
                 color=['#27917c' if value else '#a6acb5' for value in eligible])
    axes[2].invert_yaxis()
    axes[2].set_yticks(range(len(clusters)), [f'C{g["cluster"]:02d}' for g in clusters])
    axes[2].axvline(environment['common_FP_reference'], color='#304465', ls='--')
    axes[2].set_xlim(0, .31)
    axes[2].set_title('Frozen Cal-normal FP references')
    axes[2].set_xlabel('Predicted unmatched fraction\nNot an IoU threshold or a probability')
    for i, value in enumerate(references):
        axes[2].text(value + .004, i, f'{value:.3f}' + (' / fallback' if not eligible[i] else ''),
                     va='center', fontsize=9)
    fig.suptitle(f'RGB context audit | weather AMI={environment["weather_AMI"]:.3f}, '
                 f'lighting AMI={environment["lighting_AMI"]:.3f}, '
                 f'OOD={environment["OOD_rate"]:.1%}\n'
                 'SDK labels are evaluation only; AMI is not classification accuracy.', fontsize=15)
    for extension in ['png', 'svg']:
        fig.savefig(args.output / ('03_environment_references.' + extension), dpi=150)
    plt.close(fig)

    variants = next(c for c in sources['target_sensitivity.json']['cohorts']
                    if c['cohort'] == 'geometry_confirmation_v1')['variants']
    rows = []
    for variant in variants:
        metrics = variant['groups']['overall']
        new = metrics['policies']['same_GP_global']['macro_recall']
        old = metrics['policies']['legacy']['macro_recall']
        rows.append([variant['recipe'].replace('coherent16_r1', 'Proxy /r1').replace('fullGT_', 'Full GT /'),
                     variant['support_pixels'], f'{variant["correct_fraction"]:.0%}',
                     metrics['near_FN'], metrics['near_FP'], metrics['normal'],
                     'N/A' if new is None or old is None else f'{(new - old) * 100:+.2f}pp'])
    fig, ax = plt.subplots(figsize=(13, 5.5), layout='constrained')
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=['FN reference', 'Min.pixels', 'Match fraction',
                     'Near FN', 'Near FP', 'Normal', 'New-GP gain'], loc='center', cellLoc='center',
                     colWidths=[.23, .12, .14, .12, .12, .12, .15])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#304465')
            cell.set_text_props(color='white', weight='bold')
        elif row == 1:
            cell.set_facecolor('#e1f1ec')
    fig.suptitle('Label sensitivity with identical frozen selections\n'
                 'First data row remains primary. No alternate target was selected after outcomes.', fontsize=15)
    for extension in ['png', 'svg']:
        fig.savefig(args.output / ('04_target_sensitivity.' + extension), dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 8), layout='constrained')
    y = np.arange(len(clusters))
    normal = np.array([g['normal'] for g in clusters])
    positive = np.array([g['critical'] for g in clusters])
    unknown = np.array([g['rows'] - g['normal'] - g['critical'] for g in clusters])
    axes[0].barh(y, normal, color='#83b6a9', label='Proxy-negative')
    axes[0].barh(y, positive, left=normal, color='#df8b30', label='Proxy-positive')
    axes[0].barh(y, unknown, left=normal + positive, color='#aaa', label='Unknown')
    for i, group in enumerate(clusters):
        if group['critical']:
            axes[0].text(group['rows'] + 1, i, f'{group["critical"]}/{group["rows"]}',
                         va='center', fontsize=10)
    axes[0].set_xlim(0, max(g['rows'] for g in clusters) * 1.2)
    axes[0].set_xlabel('Confirmation images (labels joined after RGB clustering)')
    axes[0].set_title('Some RGB contexts contain more review targets')
    axes[0].legend(fontsize=10, loc='lower right')
    support = [g['frozen_FP_reference'].get('normal_rows', 0) for g in clusters]
    axes[1].barh(y, support, color=['#27917c' if e else '#a6acb5' for e in eligible])
    axes[1].axvline(30, ls='--', color='#304465', label='Minimum normal support =30')
    axes[1].set_xlabel('Cal-normal images for frozen context reference')
    axes[1].set_title('C04 has only21 Cal normals: common fallback')
    axes[1].legend(fontsize=10, loc='lower right')
    for ax in axes:
        ax.set_yticks(y, [f'C{g["cluster"]:02d}' for g in clusters])
        ax.invert_yaxis()
    fig.suptitle('Context coverage diagnosis, not a new cluster-based failure rule\n'
                 'C04:26/40 proxy-positive; C15:1/40. Both contain snowy05:00/21:00 images.',
                 fontsize=15)
    for extension in ['png', 'svg']:
        fig.savefig(args.output / ('05_context_target_coverage.' + extension), dpi=170)
    plt.close(fig)
    for svg in args.output.glob('*.svg'):
        # SVG path separators remain newlines; normalize generated line endings.
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    receipt = dict(version='published-visibility-figures-1', utc=datetime.now(timezone.utc).isoformat(),
                   source_sha256=digest(Path(__file__)),
                   inputs={name: digest(args.evidence / name) for name in names},
                   outputs={p.name: digest(p) for p in args.output.iterdir() if p.is_file()},
                   raw_data_or_models_loaded=False, adoption_changed=False)
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Published aggregate figures rebuilt; no raw data or models read.')


if __name__ == '__main__':
    main()

"""Plot the registered secondary control without changing primary adoption."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from common.bridge import sha256_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the previous control figure')
    result = json.loads(a.report.read_text())
    if result['primary_adoption_changed']:
        raise ValueError('secondary control must not replace the frozen primary')
    names = ['replay_only', 'Random_selected', 'GP_selected', 'GT_guided']
    labels = ['Replay only', 'Random + replay', 'GP + replay', 'GT-guided + replay']
    records = [result['models'][n]['fresh_JPEG90'] for n in names]
    if len({r['rows'] for r in records}) != 1:
        raise ValueError('different control populations')
    colors = ['#8798a9', '#226eb5', '#4e9383', '#d28e35']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for ax, field, scale, ylabel in [
            (axes[0], 'supported_road_macro_iou', 1, 'Supported road-macro lane IoU'),
            (axes[1], 'near_supported_error_rate', 100, 'Near supported-error incidence (%)')]:
        bars = ax.bar(labels, [r[field] * scale for r in records], color=colors)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
        for bar, row in zip(bars, records):
            value = row[field] * scale
            label = f'{value:.3f}' if scale == 1 else f'{value:.2f}%'
            ax.text(bar.get_x() + bar.get_width() / 2, value + .005 * scale,
                    label, ha='center', fontsize=9)
        ax.set_ylim(0, max(r[field] * scale for r in records) * 1.18)
    fig.suptitle('Secondary matched-budget control: replay and added-data banks', weight='bold')
    fig.text(.5, .008, 'Same parent/loss/seed and18k optimizer steps. New banks replace half the replay draws; one seed. The frozen primary stays unchanged.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .04, 1, .96])
    a.output.mkdir(parents=True)
    for suffix in ['png', 'svg']:
        fig.savefig(a.output / ('10_full_budget_replay_control.' + suffix), dpi=180, bbox_inches='tight')
    (a.output / 'control_figure_data.json').write_text(json.dumps(dict(
        models={name: result['models'][name] for name in names},
        comparisons=result['comparisons'], source_report_sha256=sha256_file(a.report),
        source_sha256=sha256_file(Path(__file__)), primary_adoption_changed=False), indent=2) + '\n')


if __name__ == '__main__':
    main()

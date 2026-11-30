"""Render the qualified opened-data replay counts from published aggregate JSON."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve existing figure exports')
    data = json.loads(a.report.read_text())
    if (data['rows'] != 1675 or data['runs'] != 96 or data['new_policy_adopted']
            or data['physical_visibility_truth_certified']):
        raise ValueError('expected the qualified opened-data1675-frame diagnostic')
    a.output.mkdir(parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    names = ['GP_current', 'IoU07_counterfactual']
    labels = ['Current GP', 'IoU0.7 comparator']
    colors = ['#245889', '#bc6c34']
    x = np.arange(3)
    for k, (name, label, color) in enumerate(zip(names, labels, colors)):
        results = data['results'][name]
        values = [results[g]['error_runs_with_review_request'] for g in ['overall', 'night', 'junction']]
        bars = axes[0].bar(x+(k-.5)*.34, values, .34, label=label, color=color)
        axes[0].bar_label(bars, labels=[str(v)+'/'+str(results[g]['error_runs'])
            for v, g in zip(values, ['overall', 'night', 'junction'])], fontsize=10, padding=4)
    axes[0].set_xticks(x, ['Overall', 'Night', 'Junction'])
    axes[0].set_ylim(0, 88)
    axes[0].set_ylabel('Proxy-error runs with a review request')
    axes[0].legend(frameon=False, loc='upper right', fontsize=9)
    for k, name in enumerate(names):
        r = data['results'][name]['overall']
        unknown = r['unique_referenced_frames']-r['critical_frames_referenced']-r['normal_referenced_frames']
        base = 0
        for value, label, color in [(r['critical_frames_referenced'], 'Proxy error', '#b24545'),
                                    (r['normal_referenced_frames'], 'Proxy negative/context', '#a9b6c4'),
                                    (unknown, 'Unknown', '#d7ab36')]:
            axes[1].bar(k, value, bottom=base, color=color, label=label if k == 0 else None)
            if value > 80:
                axes[1].text(k, base+value/2, str(value), ha='center', va='center', fontsize=11)
            base += value
        axes[1].text(k, base+15, str(base), ha='center', fontsize=11)
    axes[1].set_xticks(range(2), labels)
    axes[1].set_ylim(0, 1530)
    axes[1].set_ylabel('Unique frame references including pre/post context')
    axes[1].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('Opened capture-cadence replay — not a live clip-rate benchmark', fontsize=14)
    fig.text(.5, .025, 'Different storage budgets; zero simulated inference latency; '
             'short fragments are end-censored. All deployed criteria unchanged.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .93))
    for suffix in ['png', 'svg']:
        path = a.output/('01_reference_replay.'+suffix)
        fig.savefig(path, dpi=160)
        if suffix == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (a.output/'receipt.json').write_text(json.dumps(dict(
        report_sha256=sha(a.report), source_sha256=sha(Path(__file__)),
        outputs={p.name: sha(p) for p in sorted(a.output.iterdir())}), indent=2)+'\n')


if __name__ == '__main__':
    main()

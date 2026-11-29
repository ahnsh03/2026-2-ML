"""Plot actual native recording/recovery telemetry, without image or GT ledgers."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from common.bridge import sha256_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['status-series', 'policy', 'operational-evidence', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the previous telemetry export')
    evidence = json.loads(a.operational_evidence.read_text())
    policy = json.loads(a.policy.read_text())
    if (not evidence['final_weather_check']['verified']
            or evidence['source_evidence']['weather']['recording_policy_sha256'] != sha256_file(a.policy)):
        raise ValueError('native recording policy or recovery evidence differs')
    rows = [json.loads(line) for line in a.status_series.read_text().splitlines()]
    begin = datetime.fromisoformat(rows[0]['utc'])
    t = np.array([(datetime.fromisoformat(r['utc']) - begin).total_seconds() for r in rows])
    status = [r['monitor'] for r in rows]
    if any(s['uses_ground_truth'] or s['idle_RGB_files_written'] != 0 for s in status):
        raise ValueError('expected GT-free event-only native series')
    iou = np.array([s['estimated_iou'] for s in status])
    score = np.array([s['predicted_review_score'] for s in status])
    recording = np.array([int(s['recording']) for s in status])
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1.2, .65]))
    axes[0].plot(t, iou, color='#226eb5', lw=1.8)
    axes[0].set(ylabel='Estimated lane IoU', ylim=(0, 1.05))
    axes[1].plot(t, score, color='#a46420', lw=1.6, label='Raw GP review utility')
    axes[1].axhline(policy['entry_score'], color='#b13741', ls='--', label='Entry (2 high observations)')
    axes[1].axhline(policy['exit_score'], color='#37885c', ls=':', label='Exit (3 low observations)')
    axes[1].set_ylabel('Review utility\n(not probability)')
    axes[1].legend(fontsize=8, loc='upper right')
    axes[2].step(t, recording, where='post', color='#bc3a43')
    axes[2].fill_between(t, 0, recording, step='post', alpha=.2, color='#bc3a43')
    axes[2].set(yticks=[0, 1], yticklabels=['RAM only', 'Recording'], ylim=(-.12, 1.35),
                xlabel='Actual elapsed seconds')
    phases = []
    previous = None
    for time_value, row in zip(t, rows):
        tag = (row['condition']['weather'], row['condition']['hour'])
        if tag != previous:
            phases.append(dict(seconds=float(time_value), weather=tag[0], hour=tag[1]))
            previous = tag
    for i, phase in enumerate(phases):
        x = phase['seconds']
        for ax in axes:
            if i:
                ax.axvline(x, color='#8795a2', lw=.8, alpha=.7)
        end = phases[i + 1]['seconds'] if i + 1 < len(phases) else t[-1]
        axes[0].text((x + end) / 2, .99, ('Snowy' if phase['weather'] == 5 else 'Sunny')
            + f" H{phase['hour']:02d}", ha='center', va='top', fontsize=10)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Native GP monitor: recording begins, persists, and ends after recovery', weight='bold')
    fig.text(.5, .01, 'No online GT or vehicle commands. Idle RGB files on disk: 0. Weather lines mark setter readback-ready times; transition rendering starts earlier.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .035, 1, .96])
    a.output.mkdir(parents=True)
    for suffix in ['png', 'svg']:
        fig.savefig(a.output / ('11_native_recording_recovery.' + suffix), dpi=180, bbox_inches='tight')
    data = dict(seconds=t.tolist(), estimated_iou=iou.tolist(), raw_review_utility=score.tolist(),
        recording=recording.tolist(), phases=phases, entry=policy['entry_score'], exit=policy['exit_score'],
        source_series_sha256=sha256_file(a.status_series), source_policy_sha256=sha256_file(a.policy),
        source_operational_evidence_sha256=sha256_file(a.operational_evidence), source_sha256=sha256_file(Path(__file__)),
        scope='Actual telemetry, not simulated values. Estimates are not GT. External SDK weather labels are plot annotations only.')
    (a.output / 'telemetry_figure_data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

"""Plot frozen-bank diagnostics and completed, equally budgeted training traces."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common.bridge import sha256_file


ARMS = ['RF3072', 'GP3072', 'Random3072']
LABELS = ['RF selection', 'GP selection', 'Random selection']
COLORS = ['#178282', '#5368b6', '#bb8857']


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('preserve the previous figures')
    study = args.study
    diagnostic_path = study/'reports/frozen_bank_GT_diagnostic_v2.json'
    diagnostic = read(diagnostic_path)
    protocol_path = study/'protocol/training_matched.json'
    protocol = read(protocol_path)
    complete_path = study/'reports/training_complete.json'
    complete = read(complete_path)
    if (not diagnostic['banks_unchanged'] or diagnostic['retuning_performed']
            or protocol['selection_arms'] != ARMS
            or [v['arm'] for v in complete['records']] != ARMS
            or any(v['status'] != 'complete' for v in complete['records'])):
        raise ValueError('bank or training comparison is incomplete')
    traces = {}; inputs = dict(bank_diagnostic=sha256_file(diagnostic_path),
        protocol=sha256_file(protocol_path), training_complete=sha256_file(complete_path))
    for arm in ARMS:
        run = study/'runs'/(arm+'_s291129')
        summary = read(run/'summary.json')
        source = run/'training_steps.jsonl'
        records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        steps = np.asarray([v['step'] for v in records])
        losses = np.asarray([v['losses']['loss'] for v in records], float)
        if (summary['status'] != 'complete' or summary['steps'] != protocol['steps']
                or summary['new_rows'] != 3072 or summary['replay_rows'] != 31121
                or summary['protocol_sha256'] != inputs['protocol']
                or not (run/'_SUCCESS').exists()
                or steps[-1] != protocol['steps'] or np.any(np.diff(steps) <= 0)
                or not np.isfinite(losses).all()):
            raise ValueError('unmatched or invalid training trace: '+arm)
        traces[arm] = steps, losses, summary
        inputs[arm+'_steps'] = sha256_file(source)
        inputs[arm+'_summary'] = sha256_file(run/'summary.json')
    args.output.mkdir(parents=True)
    plt.rcParams.update({'font.size': 15, 'axes.titlesize': 19,
        'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})
    artifacts = {}
    def save(fig, name):
        for extension in ['png', 'svg']:
            path = args.output/(name+'.'+extension)
            fig.savefig(path, dpi=100)
            artifacts[path.name] = dict(sha256=sha256_file(path), width=1600, height=900)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), layout='constrained')
    utility = [diagnostic['results'][arm]['overall']['mean_supported_error_utility'] for arm in ARMS]
    near = [diagnostic['results'][arm]['overall']['near_error_rows'] for arm in ARMS]
    for ax, values, metric, ylabel in [(axes[0], utility, 'mean_utility', 'Mean supported-error utility'),
                                      (axes[1], near, 'near_errors', 'Near-error frames in the 3,072-frame bank')]:
        reference = diagnostic['random100_quota_matched_reference'][metric]
        ax.axhspan(*reference['central95'], color='#bb8857', alpha=.15,
            label='Central 95% of 100 quota-matched random draws')
        ax.axhline(reference['mean'], color='#bb8857', ls='--', label='Mean of 100 random draws')
        bars = ax.bar(LABELS, values, color=COLORS, alpha=.9)
        ax.bar_label(bars, fmt='%.3f' if metric == 'mean_utility' else '%d', padding=4)
        ax.set(ylabel=ylabel, ylim=(0, max(values)*1.32))
        ax.tick_params(axis='x', labelrotation=15)
    axes[0].axhline(diagnostic['GT_only_oracle']['mean_supported_error_utility'],
        color='#657385', ls=':', label='GT oracle (never used for admission)')
    axes[0].legend(loc='upper left', fontsize=11)
    axes[0].set_title('Harder-scene enrichment after RGB admission')
    axes[1].set_title('Matched road / weather / hour quotas')
    fig.suptitle('Post-admission bank diagnosis on parent r2; not final confirmation', fontsize=22)
    fig.supxlabel('Bank fraction: '+format(diagnostic['training_bank_fraction']*100, '.1f')+
        '% of eligible frames. This is separate from the 10% review budget.', fontsize=14)
    save(fig, '01_frozen_training_bank_diagnostic')
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), layout='constrained')
    durations = []
    for arm, label, color in zip(ARMS, LABELS, COLORS):
        steps, loss, summary = traces[arm]
        # Fixed 1,000-update blocks; use actual logged steps, without interpolation.
        block_steps = []; block_loss = []
        for start in range(0, protocol['steps'], 1000):
            mask = (steps > start) & (steps <= start+1000)
            if mask.any():
                block_steps.append(float(steps[mask].mean()))
                block_loss.append(float(loss[mask].mean()))
        axes[0].plot(steps, loss, color=color, alpha=.12, lw=.7)
        axes[0].plot(block_steps, block_loss, color=color, label=label, lw=2.5)
        durations.append(summary['elapsed_seconds']/3600)
    axes[0].set(xlabel='Optimizer updates', ylabel='Supervised + replay-distillation training loss',
        title='Different banks: loss is not held-out accuracy')
    axes[0].legend()
    bars = axes[1].bar(LABELS, durations, color=COLORS)
    axes[1].bar_label(bars, fmt='%.2f h', padding=4)
    axes[1].set(ylabel='Elapsed training hours', title='Same r2 parent, full 31,121-frame replay',
        ylim=(0, max(durations)*1.3))
    axes[1].tick_params(axis='x', labelrotation=15)
    fig.suptitle('Matched optimization: 18,000 updates per arm, one seed, fixed endpoints', fontsize=22)
    fig.supxlabel('No checkpoint selection on confirmation. Retention and final quality are evaluated separately.', fontsize=14)
    save(fig, '02_matched_training_traces')
    (args.output/'figures.json').write_text(json.dumps(dict(version='matched-training-figures-1',
        artifacts=artifacts, input_sha256=inputs, source_sha256=sha256_file(Path(__file__)),
        changes_admission_or_model=False, reads_confirmation=False,
        scope='Frozen training-bank diagnosis and optimization traces. Neither establishes independent retraining benefit.'),
        indent=2, allow_nan=False)+'\n')
    print('MATCHED TRAINING FIGURES', len(artifacts), flush=True)


if __name__ == '__main__':
    main()

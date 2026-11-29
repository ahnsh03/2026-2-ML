"""Visualize model-implied GT planning; no new labels are observed or means updated."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from common.bridge import sha256_file
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the previous planning figure')
    summary = json.loads((a.plan / 'summary.json').read_text())
    source = a.plan / 'candidate_quality_vectors.npz'
    if sha256_file(source) != summary['candidate_quality_vectors_sha256']:
        raise ValueError('candidate vectors/covariance changed')
    manifest = a.plan / 'annotation_queue.jsonl'
    if sha256_file(manifest) != summary['source_manifest_sha256'] or summary['GT_labels_observed'] != 0:
        raise ValueError('expected the unchanged hypothetical annotation plan')
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    with np.load(source, allow_pickle=False) as z:
        c, ids = z['latent_covariance'], z['sample_id'].tolist()
    chosen = [ids.index(row['sample_id']) for row in rows]
    noise = summary['assumed_GP_residual_noise_variance_IoU_squared']
    after = c - c[:, chosen] @ np.linalg.solve(c[np.ix_(chosen, chosen)] + noise * np.eye(len(chosen)), c[chosen])
    if not np.isfinite(after).all() or np.diag(after).min() < -1e-8:
        raise ValueError('invalid planned-label posterior covariance')
    before_sd = np.sqrt(np.maximum(np.diag(c), 0))
    after_sd = np.sqrt(np.maximum(np.diag(after), 0))
    if np.any(after_sd > before_sd + 1e-8):
        raise ValueError('conditional covariance unexpectedly increased')
    labels = ['A' + str(i + 1) + ('*' if i in chosen else '') for i in range(len(ids))]
    correlation = c / np.maximum(before_sd[:, None] * before_sd[None, :], 1e-16)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw=dict(width_ratios=[1, 1.65]))
    image = axes[0].imshow(correlation, vmin=-1, vmax=1, cmap='coolwarm')
    axes[0].set_xticks(range(len(ids)), labels, rotation=90, fontsize=7)
    axes[0].set_yticks(range(len(ids)), labels, fontsize=7)
    axes[0].set_title('Fitted-GP posterior correlation\nActual retained anchor features', fontsize=11)
    fig.colorbar(image, ax=axes[0], fraction=.046, pad=.04)
    x = np.arange(len(ids))
    axes[1].bar(x - .19, before_sd, width=.38, color='#8798a9', label='Before the annotation plan')
    axes[1].bar(x + .19, after_sd, width=.38, color='#226eb5', label='If the 8 planned labels were obtained')
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set_ylabel('Model-implied latent IoU SD')
    axes[1].set_title('Covariance planning; no predictive mean update performed', fontsize=11)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=.18)
    axes[1].spines[['top', 'right']].set_visible(False)
    fig.suptitle('GP exploration within existing review clips', weight='bold', fontsize=15)
    fig.text(.5, .015, '* Planned GT candidate. No new GT labels, RGB recording or measured accuracy gain. Residual-noise variance is a fitted GP assumption.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .05, 1, .95])
    a.output.mkdir(parents=True)
    for suffix in ['png', 'svg']:
        fig.savefig(a.output / ('12_GP_annotation_planning.' + suffix), dpi=180, bbox_inches='tight')
    result = dict(candidate_aliases=['A' + str(i + 1) for i in range(len(ids))],
        selected_indices=chosen, before_latent_IoU_SD=before_sd.tolist(), planned_latent_IoU_SD=after_sd.tolist(),
        assumed_GP_residual_noise_variance_IoU_squared=noise,
        source_plan_summary_sha256=sha256_file(a.plan / 'summary.json'),
        source_candidate_pack_sha256=sha256_file(source), source_sha256=sha256_file(Path(__file__)),
        GT_labels_observed=0, predictive_means_updated=False,
        scope='Hypothetical covariance effect under the fitted GP. Not measured GT-label efficiency or a neural retraining result.')
    (a.output / 'planning_figure_data.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

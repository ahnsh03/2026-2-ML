"""Describe supported precision/recall review labels; never retune the policy."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
import numpy as np
from common.bridge import sha256_file
from quality_estimation.review_targets import support_aware_targets, review_target_definition, IMAGE_BANDS


def summarize(path):
    with np.load(path, allow_pickle=False) as z:
        counts = z['counts']
    target = support_aware_targets(counts)
    support = review_target_definition()['support_pixels']
    bands = {}
    def percentiles(values):
        valid = values[np.isfinite(values)]
        return np.quantile(valid, [.1, .5, .9]).tolist() if len(valid) else None
    for name in ['near', 'far', 'offroad']:
        tp, fp, fn = counts[:, IMAGE_BANDS[name], :].sum(1).T
        gt, pred = tp + fn, tp + fp
        recall = np.divide(tp, gt, out=np.full(len(tp), np.nan), where=gt >= support)
        precision = np.divide(tp, pred, out=np.full(len(tp), np.nan), where=pred >= support)
        bands[name] = dict(GT_supported_rows=int((gt >= support).sum()),
            prediction_supported_rows=int((pred >= support).sum()),
            false_negative_rows=int(target[name]['false_negative'].sum()),
            false_positive_rows=int(target[name]['false_positive'].sum()),
            error_rows=int(target[name]['error'].sum()),
            supported_recall_percentiles10_50_90=percentiles(recall),
            supported_precision_percentiles10_50_90=percentiles(precision))
    return dict(rows=len(counts), bands=bands, source_pack_sha256=sha256_file(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', nargs='+', required=True, help='Each argument is cohort_name=NPZ_path')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the previous diagnostic')
    records = {}
    for item in a.pack:
        name, source = item.split('=', 1)
        if not name or name in records:
            raise ValueError('distinct nonempty cohort names required')
        records[name] = summarize(Path(source))
    result = dict(version='supported-target-saturation-diagnostic-1',
        target_definition=review_target_definition(), cohorts=records,
        source_sha256=sha256_file(Path(__file__)), changes_to_frozen_targets_or_policy=False,
        scope='Post-freeze descriptive audit. Precision/recall0.8 and support50 define offline review labels, '
              'not the whole-IoU0.7 diagnostic or live recording score. '
              'No physical visibility ground truth is established. '
              'All supported far errors in confirmation are disclosed; this limits interpretation of any-error precision.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

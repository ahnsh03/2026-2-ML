"""Describe original and photometric visibility-proxy review labels."""
from pathlib import Path
import argparse
import json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.review_targets import support_aware_targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['index', 'dense', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve target summaries')
    index = json.loads(a.index.read_text());result = {}
    for key, part in index.items():
        path = a.dense / (key + '.npz')
        if not path.exists():
            continue
        with np.load(path) as z:
            if z['ids'].tolist() != [r['sample_id'] for r in part['rows']]:
                raise ValueError('target-summary membership differs')
            counts = {n: z[n] for n in z.files if n.startswith('counts')}
        hours = np.array([r['hour'] for r in part['rows']])
        roads = np.array([r.get('site', r.get('group')) for r in part['rows']])
        gt_all = (counts['counts'][:, :, 0] + counts['counts'][:, :, 2]).sum(1)
        results = {}
        for name, c in counts.items():
            targets = support_aware_targets(c)
            retained = (c[:, :, 0] + c[:, :, 2]).sum(1)
            fraction = np.divide(retained, gt_all, out=np.full(len(c), np.nan), where=gt_all > 0)
            def subset(mask):
                errors = targets['error_targets'][mask]
                f = fraction[mask];f = f[np.isfinite(f)]
                return dict(rows=int(mask.sum()), near_errors=int(errors[:, 0].sum()),
                            far_errors=int(errors[:, 1].sum()), offroad_fp=int(errors[:, 2].sum()),
                            no_review_error_rows=int((~errors.any(1)).sum()),
                            median_retained_GT_fraction=float(np.median(f)) if len(f) else None)
            results[name] = dict(overall=subset(np.ones(len(c), bool)),
                                 by_hour={str(h): subset(hours == h) for h in np.unique(hours)},
                                 by_road={str(r): subset(roads == r) for r in np.unique(roads)})
        result[key] = dict(source_pack_sha256=sha256_file(path), targets=results)
    report = dict(version='visibility-review-target-summary-1', cohorts=result,
                  index_sha256=sha256_file(a.index), source_sha256=sha256_file(Path(__file__)),
                  scope='Descriptive target audit. A smaller proxy-error count is not measured improvement of the perception model or proof of physical visibility.')
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: {n: x['overall'] for n, x in v['targets'].items()} for k, v in result.items()}, indent=2))


if __name__ == '__main__':
    main()

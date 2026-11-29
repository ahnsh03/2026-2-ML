"""Reprocess retained dense masks into compact tolerance targets; no new RGB."""
from pathlib import Path
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common.bridge import sha256_file
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.tolerant_review import tolerant_statistics, tolerant_review_definition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense-pack', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve target augmentations')
    receipt = json.loads(a.dense_pack.with_suffix('.json').read_text())
    if receipt['sha256'] != sha256_file(a.dense_pack):
        raise ValueError('dense mask bytes changed')
    with np.load(a.dense_pack) as z:
        gt, pred = z['gt_bits'], z['pred_bits']
        compact = {k: z[k] for k in z.files if k.startswith('counts') or k in ['ids','pixel_sha256','input_pixel_sha256']}
    regions = SpatialProfile.load().native[::2, ::2]
    def one(i):
        g = np.unpackbits(gt[i]).reshape(360, 640).astype(bool)
        q = np.unpackbits(pred[i]).reshape(360, 640).astype(bool)
        return [tolerant_statistics(q, g, regions, r) for r in [0, 1, 2]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, range(len(gt))))
    for r in [0, 1, 2]:
        compact['stats_r' + str(r)] = np.stack([row[r] for row in rows])
    exact = compact['counts'];s = compact['stats_r0']
    if not (np.array_equal(s[:, :, 0], exact[:, :, 0] + exact[:, :, 2]) and
            np.array_equal(s[:, :, 2], exact[:, :, 0] + exact[:, :, 1]) and
            np.array_equal(s[:, :, 1], exact[:, :, 0]) and np.array_equal(s[:, :, 3], exact[:, :, 0])):
        raise ValueError('radius0 must reproduce original counts exactly')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **compact)
    out = dict(receipt, sha256=sha256_file(a.output), dense_source_sha256=sha256_file(a.dense_pack),
               tolerant_definitions={str(r): tolerant_review_definition(r) for r in [0, 1, 2]},
               source_sha256=sha256_file(Path(__file__)), raw_RGB_copies=0, raw_GT_counts_changed=False,
               tolerance_zero_parity=True)
    a.output.with_suffix('.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print('COMPLETE tolerant targets',len(gt), flush=True)


if __name__ == '__main__':
    main()

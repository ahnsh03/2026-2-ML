"""Recompute dense masks and RGB/GT-only visibility targets for a fixed model."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from common.bridge import load_target_model, sha256_file
from quality_estimation.build_dataset import collate, worker_init
from quality_estimation.native import JpegNativeSamples
from quality_estimation.perception_identity import resolve_quality_perception
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.visibility_targets import (
    visibility_definition, local_visibility_cues, visible_gt_mask, visibility_counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['index', 'data-root', 'perception-release', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--reference-packs', type=Path)
    p.add_argument('--keys', nargs='+')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve dense mask and visibility experiments')
    a.output.mkdir(parents=True)
    index = json.loads(a.index.read_text())
    references = json.loads(a.reference_packs.read_text()) if a.reference_packs else {}
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint, identity, _ = resolve_quality_perception(None, None, release=a.perception_release)
    model = load_target_model(checkpoint, torch.device('cuda'), weights='model')
    profile = SpatialProfile.load();regions = profile.native[::2, ::2]
    definitions = dict(contrast02=visibility_definition(.02),
                       contrast04=visibility_definition(.04),
                       contrast02_cnr1=visibility_definition(.02, 1.))
    receipts = {}
    for key in a.keys or list(index):
        started = time.monotonic();rows = index[key]['rows']
        loader = DataLoader(JpegNativeSamples(a.data_root, rows, 90), batch_size=1,
                            num_workers=4, collate_fn=collate, worker_init_fn=worker_init)
        values = []
        def one(item, mask):
            gt = np.isin(item['target'][12:372], [1, 2])
            rgb = cv2.resize(item['rgb'], (640, 360), interpolation=cv2.INTER_AREA)
            cues = local_visibility_cues(rgb, gt)
            result = dict(gt_bits=np.packbits(gt), pred_bits=np.packbits(mask),
                          counts=visibility_counts(mask, gt, gt, regions),
                          input_pixel_sha256=item['input_pixel_sha256'],
                          pixel_sha256=item['pixel_sha256'])
            for name, spec in definitions.items():
                visible = visible_gt_mask(gt, cues, spec)
                result['visible_bits_' + name] = np.packbits(visible)
                result['counts_' + name] = visibility_counts(mask, gt, visible, regions)
            return result
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
            futures = []
            for images, items in loader:
                _, mark = model.model(images.cuda(non_blocking=True))
                mask = np.isin(mark.float().softmax(1)[0, :, 12:372].argmax(0).cpu().numpy(), [1, 2])
                futures.append(pool.submit(one, items[0], mask))
                if len(futures) >= 32:
                    values.extend(f.result() for f in futures);futures = []
                if (len(values) + len(futures)) % 250 == 0:
                    print(key, len(values) + len(futures), '/', len(rows), flush=True)
            values.extend(f.result() for f in futures)
        arrays = {name: np.stack([v[name] for v in values]) for name in values[0]}
        arrays['ids'] = np.array([r['sample_id'] for r in rows])
        parity = None
        if key in references:
            reference = Path(references[key])
            with np.load(reference) as z:
                if not np.array_equal(z['ids'], arrays['ids']):
                    raise ValueError('dense/reference IDs differ: ' + key)
                for name in ['counts', 'pixel_sha256', 'input_pixel_sha256']:
                    if not np.array_equal(z[name], arrays[name]):
                        raise ValueError('dense/reference differs: ' + key + '/' + name)
            parity = dict(all_counts_and_pixel_hashes_equal=True, reference_sha256=sha256_file(reference))
        dest = a.output / (key + '.npz')
        np.savez_compressed(dest, **arrays)
        receipt = dict(rows=len(rows), elapsed_seconds=time.monotonic() - started,
                       sha256=sha256_file(dest), index_sha256=sha256_file(a.index),
                       perception_identity=identity, definitions=definitions, raw_reference_parity=parity,
                       source_sha256=sha256_file(Path(__file__)),
                       target_implementation_sha256=sha256_file(Path(__file__).resolve().parents[3] /
                                                                'src/quality_estimation/visibility_targets.py'))
        dest.with_suffix('.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        receipts[key] = receipt
        print('COMPLETE', key, receipt['elapsed_seconds'], flush=True)
    (a.output / 'complete.json').write_text(json.dumps(receipts, indent=2) + '\n')


if __name__ == '__main__':
    main()

"""Render RGB and GT-only validity proxies with no perception output panel."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from common.bridge import sha256_file
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['index', 'data-root', 'dense', 'membership', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve visibility QA images')
    a.output.mkdir(parents=True)
    index = json.loads(a.index.read_text());membership = json.loads(a.membership.read_text())
    rows = {r['sample_id']: (key, i, r) for key, part in index.items() for i, r in enumerate(part['rows'])}
    packs = {};receipts = []
    for case_number, choice in enumerate(membership):
        key, i, row = rows[choice['sample_id']]
        if key not in packs:
            with np.load(a.dense / (key + '.npz')) as z:
                packs[key] = {n: z[n] for n in z.files if n.endswith('bits') or n.startswith('visible_bits_') or n == 'ids'}
        pack = packs[key]
        if str(pack['ids'][i]) != row['sample_id']:
            raise ValueError('visual QA membership differs')
        path = a.data_root / row['image']
        if sha256_file(path) != row['expected_sha256']['rgb']:
            raise ValueError('visual QA RGB changed')
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(jpeg_roundtrip_rgb(rgb, 90), (640, 360), interpolation=cv2.INTER_AREA)
        gt = np.unpackbits(pack['gt_bits'][i]).reshape(360, 640).astype(bool)
        panels = [rgb]
        for target in ['contrast02', 'contrast04', 'contrast02_cnr1']:
            keep = np.unpackbits(pack['visible_bits_' + target][i]).reshape(360, 640).astype(bool)
            overlay = rgb.copy();overlay[gt & keep] = (40, 240, 90);overlay[gt & ~keep] = (250, 50, 230)
            panels.append(overlay)
        canvas = np.full((2 * 410 + 45, 2 * 640, 3), 245, np.uint8)
        labels = ['RGB input only', 'Contrast0.02 proxy', 'Contrast0.04 sensitivity', 'Contrast0.02 + CNR1 sensitivity']
        for j, image in enumerate(panels):
            x, y = j % 2 * 640, j // 2 * 410
            canvas[y:y + 360, x:x + 640] = image
            cv2.putText(canvas, labels[j], (x + 12, y + 388), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'Green: retained GT. Magenta: uncertain GT. Prediction hidden; not human visibility truth.',
                    (10, 845), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1, cv2.LINE_AA)
        dest = a.output / ('QA_' + str(case_number).zfill(3) + '.png')
        cv2.imwrite(str(dest), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        receipts.append(dict(case=case_number, sample_id=row['sample_id'], rationale=choice['rationale'],
                             figure_sha256=sha256_file(dest), RGB_sha256=row['expected_sha256']['rgb'],
                             perception_output_visible_to_QA=False))
    (a.output / 'receipt.json').write_text(json.dumps(dict(cases=receipts,
        membership_sha256=sha256_file(a.membership), source_sha256=sha256_file(Path(__file__))), indent=2) + '\n')


if __name__ == '__main__':
    main()

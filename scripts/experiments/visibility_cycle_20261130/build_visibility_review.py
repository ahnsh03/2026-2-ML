"""Build an outcome-independent, procedurally blinded visibility-review packet."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np

from quality_estimation.image_io import decoded_pixel_sha256, resolve_input


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['index', 'dense-pack', 'data-root', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--role', required=True)
    p.add_argument('--seed', type=int, default=301145)
    p.add_argument('--opened-development', action='store_true', required=True,
                   help='Explicitly declare these data opened; no new confirmation claim')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve existing review packets')
    rows = json.loads(a.index.read_text())[a.role]['rows']
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row['parent_session_id'], []).append(i)
    rng = np.random.default_rng(a.seed)
    # Select without reading GT, proxy targets, GP scores or NN output.
    selected = [int(rng.choice(indices)) for _, indices in sorted(groups.items())]
    rng.shuffle(selected)
    selected_receipt = dict(seed=a.seed, rows=len(rows), selected=len(selected),
                            selection='One random frame per capture condition, then randomized order',
                            outcomes_used_for_selection=False, source_role='opened_development')
    with np.load(a.dense_pack) as z:
        if z['ids'].tolist() != [r['sample_id'] for r in rows]:
            raise ValueError('dense masks and registry IDs differ')
        data = {k: z[k][selected] for k in ['gt_bits', 'pred_bits', 'input_pixel_sha256']}
    a.output.mkdir()
    assets = a.output/'assets'; assets.mkdir()
    cases = []; provenance = []
    sha = lambda b: hashlib.sha256(b).hexdigest()
    for n, i in enumerate(selected):
        row = rows[i]; case = 'case_'+str(n+1).zfill(3)
        original = resolve_input(a.data_root, row['image']).read_bytes()
        if sha(original) != row['expected_sha256']['rgb']:
            raise ValueError('source RGB bytes changed')
        image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError('front1280x720 geometry required')
        ok, encoded = cv2.imencode('.jpg', image[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('canonical JPEG encoding failed')
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded_pixel_sha256(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) != data['input_pixel_sha256'][n]:
            raise ValueError('canonical input pixels differ from masks')
        thumb = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
        gt = np.unpackbits(data['gt_bits'][n]).reshape(360, 640).astype(bool)
        prediction = np.unpackbits(data['pred_bits'][n]).reshape(360, 640).astype(bool)
        fields = dict(case_id=case)
        for key, mask, color in [('RGB', None, None), ('GT', gt, (255, 0, 255)),
                                  ('prediction', prediction, (255, 180, 0))]:
            out = thumb.copy()
            if mask is not None:
                out[mask] = np.rint(.35*out[mask]+.65*np.array(color)).astype(np.uint8)
            path = assets/(case+'_'+key+'.png')
            if not cv2.imwrite(str(path), out):
                raise ValueError('review preview could not be written')
            fields[key] = str(path.relative_to(a.output))
        cases.append(fields)
        provenance.append(dict(case_id=case, sample_id=row['sample_id'], image=row['image'],
            image_sha256=sha(original), input_pixel_sha256=str(data['input_pixel_sha256'][n]),
            parent_session_id=row['parent_session_id'], exposure_timestamp=None))
    asset_hashes = {str(path.relative_to(a.output)): sha(path.read_bytes())
                    for path in sorted(assets.iterdir())}
    packet = dict(version='blinded-visibility-packet-1', working_hw=[360, 640],
                  selection=selected_receipt, procedural_blinding=True,
                  adversarial_blinding=False, asset_sha256=asset_hashes, cases=cases)
    payload = json.dumps(packet, ensure_ascii=False, indent=2)+'\n'
    (a.output/'packet.json').write_text(payload)
    packet_sha = sha(payload.encode())
    template = Path(__file__).with_name('visibility_review.html')
    html = template.read_text().replace('__PACKET__', json.dumps(packet, ensure_ascii=False).replace('</', '<\\/'))
    html = html.replace('__PACKET_SHA__', json.dumps(packet_sha))
    (a.output/'index.html').write_text(html)
    (a.output/'provenance.local.json').write_text(json.dumps(dict(
        index_sha256=sha(a.index.read_bytes()), dense_sha256=sha(a.dense_pack.read_bytes()),
        packet_sha256=packet_sha, cases=provenance), indent=2)+'\n')
    receipt = dict(packet_sha256=packet_sha, source_sha256=sha(Path(__file__).read_bytes()),
        template_sha256=sha(template.read_bytes()), cases=len(cases), original_RGB_copies=0,
        derived_preview_images=len(cases)*3, human_annotations_available=0,
        source_role='opened_development', automatic_training_admission=False,
        physical_visibility_truth_certified=False)
    (a.output/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()

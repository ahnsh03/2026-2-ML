"""Register completed moving captures without selecting by GT/model outcome."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import cv2
import numpy as np
from common.bridge import sha256_file
from quality_estimation.image_io import decoded_pixel_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['collection', 'data-root', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--plans', type=Path, nargs='+', required=True)
    p.add_argument('--roles', nargs='+', default=['quality_fit', 'development', 'calibration'])
    p.add_argument('--routes', nargs='+')
    p.add_argument('--frames-per-condition', type=int, default=5)
    p.add_argument('--all-accepted',action='store_true',
        help='Register every complete frame for temporal replay; separate from the primary uniform-frame assessment')
    p.add_argument('--freeze', type=Path)
    p.add_argument('--acquisition-freeze', type=Path,
        help='Raw-only acquisition recipe sealed before capture. Does not assert that model weights existed before capture; outcome opening needs a separate Dev-choice seal.')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve previous registrations')
    if not 2 <= a.frames_per_condition <= 20:
        raise ValueError('bounded predeclared frame count required')
    if a.freeze and a.acquisition_freeze:
        raise ValueError('choose model/policy freeze or explicitly raw-only acquisition freeze')
    if 'confirmation' in a.roles and a.freeze is None and a.acquisition_freeze is None:
        raise ValueError('confirmation registration requires a frozen model/policy or raw-acquisition receipt')
    plans = {}
    for path in a.plans:
        spec = json.loads(path.read_text())
        plans[sha256_file(path)] = {r['route_id']: r for r in spec['routes']}
    before = []
    receipt_path = a.freeze or a.acquisition_freeze
    freeze_key = 'frozen_utc' if a.freeze else 'created_utc'
    freeze_time = datetime.fromisoformat(json.loads(receipt_path.read_text())[freeze_key]) if receipt_path else None
    index = {};raw_records = [];used = set();pixels = {};run_receipts = []
    for success in sorted((a.collection / 'runs').glob('*/_SUCCESS')):
        root = success.parent
        summary = json.loads((root / 'summary.json').read_text())
        if summary['role'] not in a.roles or a.routes and summary['route_id'] not in a.routes:
            continue
        route = plans.get(summary['plan_sha256'], {}).get(summary['route_id'])
        if route is None or route['role'] != summary['role']:
            raise ValueError('capture plan or role changed')
        records = [json.loads(s) for s in (root / 'manifest.jsonl').read_text().splitlines() if s.strip()]
        accepted = [r for r in records if r.get('accepted')]
        if len(accepted) < a.frames_per_condition:
            raise ValueError('insufficient complete frames for ' + summary['run_id'])
        if freeze_time is not None and any(datetime.fromisoformat(r['requested_utc']) < freeze_time for r in accepted):
            raise ValueError('confirmation was captured before the model/policy freeze')
        if a.all_accepted and len(accepted)>256:raise ValueError('unexpectedly large temporal capture condition')
        take = (set(range(len(accepted)))if a.all_accepted else
                set(np.linspace(0, len(accepted) - 1, a.frames_per_condition).astype(int).tolist()))
        for i, capture in enumerate(accepted):
            paths = {name: a.collection / record['path'] for name, record in capture['files'].items()}
            for name, path in paths.items():
                if sha256_file(path) != capture['files'][name]['sha256']:
                    raise ValueError('capture source changed: ' + name)
            raw_records.append(dict(sample_id=capture['sample_id'], role=summary['role'],
                route=summary['route_id'], weather=summary['weather'], hour=summary['hour'],
                selected=i in take, requested_utc=capture['requested_utc'],
                files={n: dict(path=str(path.relative_to(a.data_root)),
                    sha256=capture['files'][n]['sha256']) for n, path in paths.items()},
                file_readbacks=capture['first_seen'], exposure_timestamp=None))
            if i not in take:
                continue
            sample = capture['sample_id']
            if sample in used:
                raise ValueError('duplicate capture ID')
            used.add(sample)
            bgr = cv2.imread(str(paths['Intensity']), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.shape[:2] != (720, 1280):
                raise ValueError('front camera geometry changed')
            rgb = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB)
            digest = decoded_pixel_sha256(rgb)
            if digest in pixels:
                raise ValueError('duplicate decoded RGB: ' + sample + '/' + pixels[digest])
            pixels[digest] = sample
            position = capture['first_seen']['Intensity']['state']['state']['transform']['location']
            role = summary['role']
            row = dict(sample_id=sample, image=str(paths['Intensity'].relative_to(a.data_root)),
                       semantic=str(paths['Semantic'].relative_to(a.data_root)),
                       depth=str(paths['Depth'].relative_to(a.data_root)),
                       instance=str(paths['Instance'].relative_to(a.data_root)),
                       expected_sha256=dict(rgb=capture['files']['Intensity']['sha256'],
                                            semantic=capture['files']['Semantic']['sha256']),
                       pixel_sha256=digest, expected_pixel_sha256=digest, original_hw=[720, 1280],
                       view='front', group=route['route_id'], site=route['route_id'], cohort=role,
                       adaptation_role=role, source_role='visibility_conditional_review_study',
                       parent_session_id=summary['run_id'], simulator_release='26.R1',
                       weather=summary['weather'], hour=summary['hour'],
                       xy=[position['x'], position['y']], expected_support_stratum=route['expected_support_stratum'],
                       collection_plan_sha256=summary['plan_sha256'], exposure_timestamp=None)
            index.setdefault(role, dict(simulator_release='26.R1', rows=[]))['rows'].append(row)
        run_receipts.append(dict(run=summary['run_id'], role=summary['role'],
            raw_accepted=len(accepted), selected=len(take),
            summary_sha256=sha256_file(root / 'summary.json'),
            capture_manifest_sha256=sha256_file(root / 'manifest.jsonl')))
    if not index:
        raise ValueError('no completed requested captures')
    a.output.mkdir(parents=True)
    (a.output / 'index.json').write_text(json.dumps(index, indent=2, allow_nan=False) + '\n')
    (a.output / 'raw_front_manifest.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in raw_records))
    receipt = dict(version='visibility-capture-registration-1', registered_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha256_file(Path(__file__)), selected_rows={k: len(v['rows']) for k, v in index.items()},
        frames_per_condition=None if a.all_accepted else a.frames_per_condition,
        selection=('All complete frames for temporal replay; no GT/model outcome filtering'if a.all_accepted else
                   'Uniform temporal positions among complete frames; no GT/model outcome filtering'),
        primary_uniform_assessment=not a.all_accepted,
        original_RGB_copies=0, decoded_RGB_duplicates=0, runs=run_receipts,
        index_sha256=sha256_file(a.output / 'index.json'),
        raw_front_manifest_sha256=sha256_file(a.output / 'raw_front_manifest.jsonl'),
        freeze_sha256=sha256_file(a.freeze) if a.freeze else None,
        acquisition_freeze_sha256=sha256_file(a.acquisition_freeze) if a.acquisition_freeze else None,
        model_or_policy_frozen_before_capture=bool(a.freeze),
        scope='Common capture request and bounded readback are not camera-exposure synchronization proof. Separate content-alignment audit required.')
    (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps(receipt['selected_rows']), flush=True)


if __name__ == '__main__':
    main()

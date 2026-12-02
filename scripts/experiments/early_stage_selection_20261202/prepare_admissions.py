"""Seal nested GP/random admission manifests from already version-bound scores."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from quality_estimation.early_stage_selection import admission_orders


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--budgets', nargs='+', type=int, required=True)
    parser.add_argument('--selection-seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, help='Required for explicit existing-GT join; filenames are checked, masks are validated by the downstream cache.')
    parser.add_argument('--join-existing-GT', action='store_true',
                        help='Explicit offline join after RGB decisions are sealed; paired masks must already exist.')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve previous selections; use a new output directory')
    predictions, source = read_rows(args.predictions), read_rows(args.source_manifest)
    if not predictions or len({r['sample_id'] for r in source}) != len(source):
        raise ValueError('Nonempty predictions and unique source membership required')
    by_id = {r['sample_id']: r for r in source}
    identities = {json.dumps(r['perception_identity'], sort_keys=True) for r in predictions}
    if len(identities) != 1:
        raise ValueError('Cannot combine different perception versions')
    provenance = {(r.get('model_sha256'), r.get('profile'), r.get('regions_sha256')) for r in predictions}
    if len(provenance) != 1 or any(v is None for v in next(iter(provenance))):
        raise ValueError('One identified quality model and ROI profile required')
    ids = np.array([r['sample_id'] for r in predictions])
    if set(ids) != set(by_id) or len(ids) != len(source):
        raise ValueError('Prediction/source population or order is incomplete')
    for prediction in predictions:
        row = by_id[prediction['sample_id']]
        if prediction.get('uses_ground_truth') is not False:
            raise ValueError('Feature-only prediction provenance required')
        pixel = row.get('pixel_sha256')
        rgb = row.get('expected_sha256', {}).get('rgb')
        if pixel is None and rgb is None:
            raise ValueError('Explicit source RGB-byte or decoded-pixel identity required')
        if pixel is not None and pixel != prediction['pixel_sha256']:
            raise ValueError('Prediction/source decoded pixels differ')
        if rgb is not None and rgb != prediction.get('rgb_sha256'):
            raise ValueError('Prediction/source RGB bytes differ')
    budgets = sorted(set(args.budgets))
    if not budgets or not 1 <= min(budgets) <= max(budgets) <= len(ids):
        raise ValueError('Admission budgets must fit the provided population')
    orders = admission_orders(ids, [r['estimated_iou'] for r in predictions],
                             [r['environment_cluster'] for r in predictions], seed=args.selection_seed)
    # Check every explicit join before creating any approved GT manifest.
    if args.join_existing_GT:
        if args.data_root is None:
            raise ValueError('--data-root is required for an existing-GT join')
        chosen = {int(i) for order in orders.values() for i in order[:max(budgets)]}
        for i in chosen:
            row = by_id[str(ids[i])]
            if not row.get('semantic') or not (args.data_root / row['semantic']).is_file():
                raise ValueError('Selected paired Semantic file is absent')
            if not (args.data_root / row['image']).is_file():
                raise ValueError('Selected RGB file is absent')
    args.output.mkdir(parents=True)
    artifacts = {}
    for arm, order in orders.items():
        for budget in budgets:
            selected = [dict(sample_id=str(ids[i]), image=by_id[str(ids[i])]['image'],
                             pixel_sha256=predictions[i]['pixel_sha256'],
                             uses_GT_for_selection=False, admission_approved=False,
                             label_status='offline_GT_join_pending') for i in order[:budget]]
            path = args.output / f'{arm}_{budget}_RGB.jsonl'
            path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in selected))
            artifacts[path.name] = digest(path)
    seal = dict(version='nested-feature-only-admissions-1', utc=datetime.now(timezone.utc).isoformat(),
                prediction_sha256=digest(args.predictions), source_manifest_sha256=digest(args.source_manifest),
                perception_identity=json.loads(next(iter(identities))), budgets=budgets,
                seed=args.selection_seed, candidate_GT_arrays_opened=False, artifact_sha256=artifacts,
                quality_model_sha256=next(iter(provenance))[0], profile=next(iter(provenance))[1],
                regions_sha256=next(iter(provenance))[2],
                scope='GP estimated whole-frame IoU and frozen RGB appearance groups; no weather/time/GT in ranking.')
    seal_path = args.output / 'selection.json'
    seal_path.write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    (args.output / '_SELECTION_SEALED').write_text(digest(seal_path) + '\n')
    if args.join_existing_GT:
        for arm, order in orders.items():
            for budget in budgets:
                selected = []
                for i in order[:budget]:
                    row = by_id[str(ids[i])]
                    if not row.get('semantic'):
                        raise ValueError('Explicit existing paired Semantic path required')
                    selected.append(dict(row, adaptation_role='candidate_pool', admission_approved=True,
                                         admission_reason='Explicit offline GT join after sealed RGB decisions',
                                         selection_sha256=digest(seal_path)))
                path = args.output / f'{arm}_{budget}_GT.jsonl'
                path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in selected))
    print(f'Sealed {len(orders)} policies at {budgets}; masks remain outside the repository')


if __name__ == '__main__':
    main()

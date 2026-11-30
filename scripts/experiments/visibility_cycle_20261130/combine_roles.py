"""Combine explicit fit/Dev/Cal sources with unchanged pixels and no RGB copies."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
from common.bridge import sha256_file


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def stratified_take(data, budget, seed):
    if budget >= len(data['ids']):
        return np.arange(len(data['ids']))
    if budget < 1:
        raise ValueError('positive historical fitting budget required')
    rng = np.random.default_rng(seed);strata = {}
    for i, key in enumerate(zip(data['group'].tolist(), data['weather'].tolist(), data['hour'].tolist())):
        strata.setdefault(key, []).append(i)
    keys = sorted(strata);raw = np.array([len(strata[k]) * budget / len(data['ids']) for k in keys])
    counts = np.floor(raw).astype(int)
    order = sorted(range(len(keys)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:budget - counts.sum()]:
        counts[i] += 1
    return np.sort(np.concatenate([rng.choice(strata[k], n, replace=False) for k, n in zip(keys, counts) if n]))


def canonical_role_rows(parts,role):
    """Backfill legacy index metadata from the already verified feature pack."""
    rows=[];pixels=[]
    for part in parts:
        for original,digest in zip(part['rows'],part['data']['pixel_sha256'].tolist()):
            for key in ['pixel_sha256','expected_pixel_sha256']:
                if original.get(key)is not None and original[key]!=digest:
                    raise ValueError('index/source-pack decoded RGB digest differs')
            rows.append(dict(original,pixel_sha256=digest,current_quality_role=role))
            pixels.append(digest)
    return rows,pixels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve combined-role datasets')
    recipe = json.loads(a.recipe.read_text());schema = Path(recipe['schema'])
    a.output.mkdir(parents=True);shutil.copyfile(schema, a.output / 'schema.json')
    identity = recipe['perception_identity'];sources = {}
    for source in recipe['sources']:
        role = source['role']
        if role not in ['quality_fit', 'development', 'calibration']:
            raise ValueError('opened confirmation must be explicitly reclassified before use')
        pack = Path(source['pack']);receipt = json.loads(pack.with_suffix('.json').read_text())
        if receipt['perception_identity'] != identity or receipt['sha256'] != sha256_file(pack):
            raise ValueError('source pack identity or bytes differ')
        if receipt['schema_sha256'] != sha256_file(schema):
            raise ValueError('feature schema differs')
        index_path = Path(source['index']);index = json.loads(index_path.read_text())
        if receipt['index_sha256'] != sha256_file(index_path):
            raise ValueError('source role index differs')
        rows = index[source['key']]['rows'];data = load(pack)
        if data['ids'].tolist() != [r['sample_id'] for r in rows]:
            raise ValueError('source membership differs')
        if role == 'quality_fit' and any(r.get('adaptation_role') != 'quality_fit' for r in rows):
            raise ValueError('held-out rows cannot be promoted implicitly into fitting')
        dense_path = Path(source['dense']);dense = load(dense_path)
        dense_receipt = json.loads(dense_path.with_suffix('.json').read_text())
        if dense_receipt['perception_identity'] != identity or dense_receipt['sha256'] != sha256_file(dense_path):
            raise ValueError('source dense targets differ')
        if not np.array_equal(dense['ids'], data['ids']) or not np.array_equal(dense['counts'], data['counts']):
            raise ValueError('source dense counts differ')
        if not np.array_equal(dense['input_pixel_sha256'], data['input_pixel_sha256']):
            raise ValueError('source dense RGB differs')
        hist = load(Path(source['environment']))
        if not np.array_equal(hist['ids'], data['ids']) or not np.array_equal(hist['input_pixel_sha256'], data['input_pixel_sha256']):
            raise ValueError('source environment RGB differs')
        take = stratified_take(data, int(source.get('budget', len(rows))), recipe['seed'])
        sources.setdefault(role, []).append(dict(
            rows=[rows[i] for i in take], data={k: v[take] for k, v in data.items()},
            dense={k: v[take] for k, v in dense.items()},
            hist={k: v if k == 'columns' else v[take] for k, v in hist.items()},
            definition=dense_receipt['definitions'],
            tolerant_definitions=dense_receipt.get('tolerant_definitions'),
            provenance=dict(source_name=source['name'], rows_available=len(rows), rows_selected=len(take),
                            feature_pack_sha256=sha256_file(pack), dense_pack_sha256=sha256_file(dense_path),
                            source_index_sha256=sha256_file(index_path),
                            environment_sha256=sha256_file(Path(source['environment'])))))
    index = {};all_ids = set();all_pixels = set()
    for role, parts in sources.items():
        rows,pixels = canonical_role_rows(parts,role)
        if role == 'quality_fit' and len(rows) > 2500:
            raise ValueError('exact-GP fitting budget exceeded')
        ids = [r['sample_id'] for r in rows]
        if len(set(ids)) != len(ids) or len(set(pixels)) != len(pixels) or all_ids & set(ids) or all_pixels & set(pixels):
            raise ValueError('fit/Dev/Cal duplicates')
        all_ids.update(ids);all_pixels.update(pixels)
        index[role] = dict(simulator_release='Mixed historical and26.R1; source receipts retained', rows=rows)
    index_path = a.output / 'index.json';index_path.write_text(json.dumps(index, indent=2, allow_nan=False) + '\n')
    result = {}
    for role, parts in sources.items():
        for name in ['data', 'dense', 'hist']:
            if any(set(part[name]) != set(parts[0][name]) for part in parts):
                raise ValueError('source array inventories differ')
        if any(part['definition'] != parts[0]['definition'] for part in parts):
            raise ValueError('visibility proxy definitions differ')
        if any(part['tolerant_definitions'] != parts[0]['tolerant_definitions'] for part in parts):
            raise ValueError('image-grid tolerance definitions differ')
        if any(not np.array_equal(part['hist']['columns'], parts[0]['hist']['columns']) for part in parts):
            raise ValueError('environment histogram feature order differs')
        data = {k: np.concatenate([part['data'][k] for part in parts]) for k in parts[0]['data']}
        dense = {k: np.concatenate([part['dense'][k] for part in parts]) for k in parts[0]['dense']}
        hist = {k: parts[0]['hist'][k] if k == 'columns' else np.concatenate([part['hist'][k] for part in parts])
                for k in parts[0]['hist']}
        if any(not np.isfinite(data[k]).all() for k in ['rgb','output','relations','uncertainty','morphology','counts']):
            raise ValueError('nonfinite feature or pixel count')
        pack = a.output / (role + '.npz');dense_path = a.output / (role + '_dense.npz');hpath = a.output / (role + '_environment.npz')
        np.savez_compressed(pack, **data);np.savez_compressed(dense_path, **dense);np.savez_compressed(hpath, **hist)
        provenance = [part['provenance'] for part in parts]
        common = dict(perception_identity=identity, checkpoint_sha256=identity['checkpoint_sha256'],
            perception_weights='model_state_dict', rows=len(data['ids']), index_sha256=sha256_file(index_path),
            source_sha256=sha256_file(Path(__file__)), sources=provenance,
            rgb_input_transform=dict(kind='opencv_jpeg_roundtrip', quality=90),
            role='calibration_only' if role == 'calibration' else role)
        pack.with_suffix('.json').write_text(json.dumps(dict(common, sha256=sha256_file(pack),
            schema_sha256=sha256_file(a.output/'schema.json')), indent=2) + '\n')
        dense_path.with_suffix('.json').write_text(json.dumps(dict(common, sha256=sha256_file(dense_path),
            definitions=parts[0]['definition'], tolerant_definitions=parts[0]['tolerant_definitions']), indent=2) + '\n')
        hpath.with_suffix('.json').write_text(json.dumps(dict(common, sha256=sha256_file(hpath),
            uses_GT=False), indent=2) + '\n')
        result[role] = dict(rows=len(data['ids']), pack_sha256=sha256_file(pack),
                           dense_sha256=sha256_file(dense_path), histogram_sha256=sha256_file(hpath))
    (a.output / 'complete.json').write_text(json.dumps(dict(roles=result,
        recipe_sha256=sha256_file(a.recipe), RGB_copies=0, cross_role_ID_and_RGB_duplicates=0), indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

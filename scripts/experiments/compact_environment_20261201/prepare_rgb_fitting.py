"""Merge declared fitting populations as RGB-only inputs, preserving row roles."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve fitting receipts')
    inputs=json.loads(a.inputs.read_text());arrays=[];rows=[];schemas=[];parents=[];identity=None;transform=None
    for entry in inputs['fitting_populations']:
        path=Path(entry['pack']);receipt=json.loads(path.with_suffix('.json').read_text())
        if receipt['sha256']!=sha256_file(path):raise ValueError('fitting source pack changed')
        with np.load(path,allow_pickle=False)as z:
            data={k:z[k]for k in ['ids','rgb','pixel_sha256','input_pixel_sha256']}
        index=Path(entry['index']);require_fitting_population(data['ids'].tolist(),index,receipt)
        schema=Path(entry['schema']);spec=json.loads(schema.read_text())
        if sha256_file(schema)!=receipt['schema_sha256']:raise ValueError('source schema changed')
        if identity is not None and(receipt['perception_identity']!=identity or receipt['rgb_input_transform']!=transform):
            raise ValueError('fitting camera encoding or perception version differs')
        identity=receipt['perception_identity'];transform=receipt['rgb_input_transform']
        if schemas and any(spec[k]!=schemas[0][k]for k in ['profile','regions_sha256','rgb']):
            raise ValueError('RGB feature meanings/order/camera differ')
        schemas.append(spec);arrays.append(data);rows+=json.loads(index.read_text())['quality_fit']['rows']
        parents.append(dict(pack_sha256=sha256_file(path),index_sha256=sha256_file(index),
            schema_sha256=sha256_file(schema),rows=len(data['ids'])))
    merged={k:np.concatenate([r[k]for r in arrays])for k in arrays[0]}
    if len(set(merged['ids'].tolist()))!=len(merged['ids']):raise ValueError('fitting IDs overlap')
    if len(merged['ids'])!=len(rows):raise ValueError('fitting membership differs')
    a.output.mkdir(parents=True)
    schema={k:schemas[0][k]for k in ['profile','regions_sha256','rgb']}
    schema['version']='compact-RGB-only-fitting-schema-1'
    (a.output/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    (a.output/'index.json').write_text(json.dumps(dict(quality_fit=dict(simulator_release='26.R1',rows=rows)),indent=2)+'\n')
    pack=a.output/'quality_fit.npz';np.savez_compressed(pack,**merged)
    receipt=dict(version='compact-RGB-only-fitting-population-1',utc=datetime.now(timezone.utc).isoformat(),
        sha256=sha256_file(pack),index_sha256=sha256_file(a.output/'index.json'),
        schema_sha256=sha256_file(a.output/'schema.json'),perception_identity=identity,rgb_input_transform=transform,
        n=len(rows),parents=parents,inputs_sha256=sha256_file(a.inputs),source_sha256=sha256_file(Path(__file__)),
        duplicate_decoded_RGB=len(rows)-len(set(merged['pixel_sha256'].tolist())),
        GT_arrays_included=False,source_roles_preserved=True,held_out_rows_added=0)
    pack.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    require_fitting_population(merged['ids'].tolist(),a.output/'index.json',receipt)
    print('RGB fitting rows',len(rows),'with no GT/target/prediction arrays',flush=True)


if __name__=='__main__':main()

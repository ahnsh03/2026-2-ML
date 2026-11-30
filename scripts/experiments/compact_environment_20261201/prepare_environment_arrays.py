"""Bind existing named RGB columns to one shared compact environment artifact."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.region_feature_views import feature_matrix


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','environment','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve RGB environment references')
    spec=json.loads(a.inputs.read_text());env=CompactSceneEnvironment(a.environment);a.output.mkdir(parents=True)
    for role,entry in spec['datasets'].items():
        path=Path(entry['pack']);r=json.loads(path.with_suffix('.json').read_text())
        if r['sha256']!=sha256_file(path):raise ValueError('source feature pack changed')
        schema_path=Path(entry['schema'])
        if r['schema_sha256']!=sha256_file(schema_path):raise ValueError('source RGB schema differs')
        with np.load(path,allow_pickle=False)as z:
            d={k:z[k]for k in ['ids','rgb','pixel_sha256','input_pixel_sha256']}
        schema=json.loads(schema_path.read_text());x=feature_matrix(d,schema,env.columns)
        out=a.output/(role+'.npz');np.savez_compressed(out,X=x,columns=np.array(env.columns),
            ids=d['ids'],pixel_sha256=d['pixel_sha256'],input_pixel_sha256=d['input_pixel_sha256'])
        out.with_suffix('.json').write_text(json.dumps(dict(sha256=sha256_file(out),
            source_pack_sha256=sha256_file(path),environment_manifest_sha256=sha256_file(env.root/'environment_manifest.json'),
            source_sha256=sha256_file(Path(__file__)),GT_used=False,simulator_tags_used=False,rows=len(x)),indent=2)+'\n')
    print('COMPACT RGB REFERENCE ARRAYS COMPLETE',len(spec['datasets']),flush=True)


if __name__=='__main__':main()

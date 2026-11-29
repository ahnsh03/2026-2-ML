"""Append eight GT-free shape columns to a preserved reusable candidate pack."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.lane_shape_features import extract_lane_shape,ordered_features


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','schema','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prediction-packs',nargs='+',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve feature bank augmentations')
    receipt=json.loads(a.pack.with_suffix('.json').read_text())
    if receipt['sha256']!=sha256_file(a.pack)or receipt['schema_sha256']!=sha256_file(a.schema):raise ValueError('source feature bank changed')
    with np.load(a.pack)as z:data={k:z[k]for k in z.files}
    if 'shape'in data:raise ValueError('feature bank already contains shape')
    needed=dict(zip(data['ids'].tolist(),range(len(data['ids']))));vectors=np.full((len(needed),8),np.nan,np.float32)
    profile=SpatialProfile.load();inputs=data['input_pixel_sha256'];records=[]
    for path in a.prediction_packs:
        metadata=json.loads(path.with_suffix('.json').read_text())
        if metadata['sha256']!=sha256_file(path)or metadata['perception_identity']!=receipt['perception_identity']:raise ValueError('predictions belong to a different input/model')
        # GT arrays exist in these offline packs but are deliberately never read.
        with np.load(path)as z:
            ids=z['ids'];bits=z['pred_bits'];pixels=z['input_pixel_sha256']
        used=0
        for j,sid in enumerate(ids.tolist()):
            if sid not in needed:continue
            i=needed[sid]
            if inputs[i]!=pixels[j]:raise ValueError('prediction RGB differs')
            value=extract_lane_shape(np.unpackbits(bits[j]).reshape(360,640).astype(bool),profile)
            if np.isfinite(vectors[i]).all()and not np.array_equal(vectors[i],value):raise ValueError('duplicate prediction masks disagree')
            vectors[i]=value;used+=1
        records.append(dict(sha256=sha256_file(path),rows_used=used))
    if not np.isfinite(vectors).all():raise ValueError('missing prediction mask membership')
    schema=json.loads(a.schema.read_text());schema['shape']=ordered_features()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    schema_path=a.output.parent/'schema.json';text=json.dumps(schema,indent=2)+'\n'
    if schema_path.exists()and schema_path.read_text()!=text:raise ValueError('augmented schema differs')
    schema_path.write_text(text)
    np.savez_compressed(a.output,**data,shape=vectors)
    for key in data:
        with np.load(a.output)as z:
            if not np.array_equal(data[key],z[key],equal_nan=data[key].dtype.kind=='f'):raise ValueError('base feature bank changed')
    from quality_estimation import lane_shape_features
    result=dict(receipt,sha256=sha256_file(a.output),schema_sha256=sha256_file(schema_path),
        parent_feature_pack_sha256=sha256_file(a.pack),shape_columns=ordered_features(),
        prediction_sources=records,shape_implementation_sha256=sha256_file(Path(lane_shape_features.__file__)),
        source_sha256=sha256_file(Path(__file__)),GT_used_for_shape=False)
    a.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print('AUGMENTED',len(vectors),'rows with8 GT-free shape columns',flush=True)


if __name__=='__main__':main()

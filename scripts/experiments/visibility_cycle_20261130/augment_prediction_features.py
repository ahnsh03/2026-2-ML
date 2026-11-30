"""Append prediction geometry and RGB agreement; preserve every input/GT value."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,hashlib
import cv2
import numpy as np
from common.bridge import sha256_file
from quality_estimation import prediction_component_features as component
from quality_estimation import prediction_rgb_features as agreement
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb
from quality_estimation.image_io import decoded_pixel_sha256
from quality_estimation.spatial_features import SpatialProfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','schema','index','data-root','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--key',required=True)
    p.add_argument('--prediction-packs',nargs='+',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    if a.output.exists()or not 1<=a.workers<=8:raise ValueError('preserve feature augmentation; bounded workers required')
    receipt=json.loads(a.pack.with_suffix('.json').read_text())
    if (receipt['sha256']!=sha256_file(a.pack)or receipt['schema_sha256']!=sha256_file(a.schema)
            or receipt['index_sha256']!=sha256_file(a.index)):
        raise ValueError('source feature bank/schema/role membership changed')
    with np.load(a.pack)as z:data={k:z[k]for k in z.files}
    if 'components'in data or'agreement'in data:raise ValueError('feature bank already augmented')
    rows=json.loads(a.index.read_text())[a.key]['rows']
    if data['ids'].tolist()!=[r['sample_id']for r in rows]:raise ValueError('RGB membership/order differs')
    needed={sid:i for i,sid in enumerate(data['ids'].tolist())};masks={};sources=[]
    for path in a.prediction_packs:
        metadata=json.loads(path.with_suffix('.json').read_text())
        if metadata['sha256']!=sha256_file(path)or metadata['perception_identity']!=receipt['perception_identity']:
            raise ValueError('prediction weights or bytes changed')
        # Deliberately never read GT arrays from these offline mask packs.
        with np.load(path)as z:ids=z['ids'];bits=z['pred_bits'];pixels=z['input_pixel_sha256']
        used=0
        for j,sid in enumerate(ids.tolist()):
            if sid not in needed:continue
            i=needed[sid]
            if pixels[j]!=data['input_pixel_sha256'][i]:raise ValueError('prediction input pixels differ')
            if i in masks and not np.array_equal(masks[i],bits[j]):raise ValueError('duplicate predictions disagree')
            masks[i]=bits[j].copy();used+=1
        sources.append(dict(sha256=sha256_file(path),used=used))
    if len(masks)!=len(rows):raise ValueError('missing prediction masks')
    profile=SpatialProfile.load();cv2.setNumThreads(1)
    implementation={Path(m.__file__).name:sha256_file(Path(m.__file__))for m in [component,agreement]}
    def process(i):
        row=rows[i];path=a.data_root/row['image'];encoded=path.read_bytes()
        if hashlib.sha256(encoded).hexdigest()!=row['expected_sha256']['rgb']:raise ValueError('source RGB changed')
        bgr=cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
        rgb=jpeg_roundtrip_rgb(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),90)
        if decoded_pixel_sha256(rgb)!=data['input_pixel_sha256'][i]:raise ValueError('canonical RGB transform differs')
        mask=np.unpackbits(masks[i]).reshape(360,640).astype(bool)
        return component.extract_prediction_components(mask,profile),agreement.extract_prediction_RGB(rgb,mask,profile)
    with ThreadPoolExecutor(max_workers=a.workers)as pool:values=list(pool.map(process,range(len(rows))))
    c=np.stack([v[0]for v in values]);b=np.stack([v[1]for v in values])
    if implementation!={Path(m.__file__).name:sha256_file(Path(m.__file__))for m in [component,agreement]}:
        raise ValueError('feature implementation changed during extraction')
    schema=json.loads(a.schema.read_text());schema.update(components=component.ordered_features(),agreement=agreement.ordered_features())
    a.output.parent.mkdir(parents=True,exist_ok=True);sp=a.output.parent/'schema.json';text=json.dumps(schema,indent=2)+'\n'
    if sp.exists()and sp.read_text()!=text:raise ValueError('augmented schema changed')
    sp.write_text(text);np.savez_compressed(a.output,**data,components=c,agreement=b)
    with np.load(a.output)as z:
        for key,value in data.items():
            if not np.array_equal(value,z[key],equal_nan=value.dtype.kind=='f'):raise ValueError('base arrays changed')
    result=dict(receipt,sha256=sha256_file(a.output),schema_sha256=sha256_file(sp),
        parent_feature_pack_sha256=sha256_file(a.pack),GT_used_for_new_features=False,
        implementation_sha256=implementation,prediction_sources=sources,
        source_sha256=sha256_file(Path(__file__)),source_RGB_copies=0)
    a.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print('AUGMENTED',len(rows),'rows:6 component +6 prediction/RGB descriptors; no GT input',flush=True)


if __name__=='__main__':main()

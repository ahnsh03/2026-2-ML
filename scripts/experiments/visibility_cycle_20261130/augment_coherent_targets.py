"""Append GT-only coherent-contrast targets while preserving every base array."""
from pathlib import Path
import argparse,json
import cv2,numpy as np
from common.bridge import sha256_file
from quality_estimation import coherent_visibility
from quality_estimation.spatial_features import SpatialProfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mask-packs',type=Path,nargs='+',required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve previous target packs')
    receipt=json.loads(a.pack.with_suffix('.json').read_text())
    if receipt['sha256']!=sha256_file(a.pack):raise ValueError('base target pack changed')
    with np.load(a.pack)as z:data={k:z[k]for k in z.files}
    needed={str(sid):i for i,sid in enumerate(data['ids'])};masks={};parents=[]
    for path in a.mask_packs:
        with np.load(path)as z:
            ids=z['ids'].tolist()
            if not needed.keys()&set(ids):continue
            r=json.loads(path.with_suffix('.json').read_text())
            if r['sha256']!=sha256_file(path)or r['perception_identity']!=receipt['perception_identity']:
                raise ValueError('dense mask parent bytes or perception differ')
            pred,gt,seed,pixels=[z[k]for k in ['pred_bits','gt_bits','visible_bits_contrast02','input_pixel_sha256']]
        for j,sid in enumerate(ids):
            if sid not in needed:continue
            i=needed[sid]
            if pixels[j]!=data['input_pixel_sha256'][i]:raise ValueError('mask input pixels differ')
            entry=(pred[j],gt[j],seed[j])
            if i in masks and any(not np.array_equal(x,y)for x,y in zip(entry,masks[i])):
                raise ValueError('duplicate dense masks disagree')
            masks[i]=entry
        parents.append(dict(sha256=sha256_file(path)))
    if len(masks)!=len(data['ids']):raise ValueError('missing aligned mask parents')
    cv2.setNumThreads(1);regions=SpatialProfile.load().native[::2,::2]
    implementation=sha256_file(Path(coherent_visibility.__file__));added={}
    for band in [16,32]:
        values=[]
        for i in range(len(data['ids'])):
            pred,gt,seed=[np.unpackbits(x).reshape(360,640).astype(bool)for x in masks[i]]
            full=np.bincount(regions[gt],minlength=9)
            if not np.array_equal(full,data['stats_r1'][i,:,0]):raise ValueError('GT parent support differs')
            values.append(coherent_visibility.statistics(pred,gt,seed,regions,band))
        key='stats_coherent_contrast02_band'+str(band)+'_r1';added[key]=np.stack(values)
        if not np.array_equal(added[key][:,:,2:],data['stats_r1'][:,:,2:]):
            raise ValueError('coherent mask changed all-GT precision')
    if implementation!=sha256_file(Path(coherent_visibility.__file__)):
        raise ValueError('mask implementation changed during augmentation')
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**data,**added)
    with np.load(a.output)as z:
        for key,value in data.items():
            if not np.array_equal(value,z[key],equal_nan=value.dtype.kind=='f'):
                raise ValueError('base target array changed')
    result=dict(receipt,sha256=sha256_file(a.output),parent_target_pack_sha256=sha256_file(a.pack),
        coherent_definitions={str(b):coherent_visibility.definition(b)for b in [16,32]},
        mask_parent_sha256=parents,coherent_implementation_sha256=implementation,
        source_sha256=sha256_file(Path(__file__)),mask_uses_perception_prediction=False,
        precision_and_raw_targets_unchanged=True,human_visibility_ground_truth=False)
    a.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print('COHERENT TARGETS',len(data['ids']),'rows; raw arrays and precision unchanged',flush=True)


if __name__=='__main__':main()

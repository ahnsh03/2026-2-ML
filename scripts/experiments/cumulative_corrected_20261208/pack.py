"""Cache only image-derived values. This module never dereferences a candidate Semantic path."""
import sys
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from common_run import *
from extract import deterministic,PROFILE,COL,ENV,extract_selected_features,read_image,color_channels,decoded_pixel_sha256,jpeg_roundtrip_rgb,letterbox_bgr
RGB=COL[:10];DYNAMIC=COL[10:];STATIC=list(dict.fromkeys(RGB+ENV))
def native(r):
    b,d=read_image(Path('/'),r['image'],cv2.IMREAD_UNCHANGED)
    assert d==r['rgb_sha']
    rgb=cv2.cvtColor(color_channels(b,'RGB'),cv2.COLOR_BGR2RGB)
    assert decoded_pixel_sha256(rgb)==r['pixels']
    return jpeg_roundtrip_rgb(rgb,90)
def rgb_record(r):
    return dict(sample_id=r['sample_id'],image=r['image'],rgb_sha=r['expected_sha256']['rgb'],pixels=r['expected_pixel_sha256'],fold=r['fold'])
def tensor(r):
    rgb=native(r);im,_=letterbox_bgr(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    img=np.rint(im*255).astype(np.uint8)
    assert np.array_equal(im,img.astype(np.float32)*np.float32(1/255))
    return img,extract_selected_features(rgb,None,PROFILE,STATIC)
def pack(k):
    records=[rgb_record(r) for r in protected_rows(k)]
    dest=B/'rgb_only'/k;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    save_rows(dest/'blind.jsonl',records)
    with ThreadPoolExecutor(6) as pool:
        for start in range(0,len(records),64):
            out=dest/f'{start:05d}.npz'
            if out.is_file():continue
            batch=records[start:start+64]
            x,feat=map(np.stack,zip(*pool.map(tensor,batch)))
            tmp=out.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez(f,ids=[r['sample_id'] for r in batch],x=x,static=feat)
            tmp.replace(out)
            if start%1024==0:print('blind pack',k,start,len(records),flush=True)
    save(dest/'complete.json',dict(rows=len(records),columns=STATIC,source=sha(L/(k+'.jsonl')),blind=sha(dest/'blind.jsonl'),shards={p.name:sha(p) for p in sorted(dest.glob('*.npz'))}))
if __name__=='__main__':
    deterministic()
    for k in sys.argv[1:]:pack(k)

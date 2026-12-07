"""Recompute baseline lane IoU and visibility targets with the release Semantic; keep RGB features GT-free."""
import os
from concurrent.futures import ThreadPoolExecutor
import sys
import cv2
import numpy as np
import torch
from common.bridge import load_target_model
from camera_semantic_perception.geometry import letterbox_bgr
from quality_estimation.image_io import read_image,color_channels,decoded_pixel_sha256
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb
from quality_estimation.visibility_targets import local_visibility_cues,visible_gt_mask,visibility_definition
from quality_estimation.coherent_visibility import retained_GT
from quality_estimation.tolerant_review import tolerant_statistics
from quality_estimation.roi10 import reduce_heads
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.selected_region_features import extract_selected_features
from quality_estimation.compact_environment import raw_columns
from quality_estimation.region_feature_views import feature_matrix
from job import *
PROFILE=SpatialProfile.load()
REG=PROFILE.native[::2,::2]
VIS=visibility_definition(.02)
COL=json.loads((PILOT/'gp_report.json').read_text())['selected_columns']['q28']
ENV=raw_columns('photometric8')
UNION=list(dict.fromkeys(COL+ENV))
STEPSIZE=256
def read_native(r):
    rgb,digest=read_image(Path('/'),r['image'],cv2.IMREAD_UNCHANGED)
    sem,gt_hash=read_image(Path('/'),r['semantic'],cv2.IMREAD_UNCHANGED)
    assert digest==r['expected_sha256']['rgb'] and gt_hash==r['expected_sha256']['semantic']
    rgb=cv2.cvtColor(color_channels(rgb,'RGB'),cv2.COLOR_BGR2RGB)
    assert decoded_pixel_sha256(rgb)==r['expected_pixel_sha256']
    rgb=jpeg_roundtrip_rgb(rgb,90)
    image,geom=letterbox_bgr(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    sem=color_channels(sem,'Semantic');assert sem.shape==rgb.shape==(720,1280,3)
    # Native class 1 and 2 union after the production nearest-neighbor transform.
    grid=cv2.resize(sem,(640,360),interpolation=cv2.INTER_NEAREST)
    gt=(cv2.inRange(grid,(255,255,255),(255,255,255))|cv2.inRange(grid,(0,255,255),(0,255,255)))>0
    small=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
    seed=visible_gt_mask(gt,local_visibility_cues(small,gt),VIS)
    visible=retained_GT(gt,seed,16)
    return image,geom,rgb,gt,visible
def stats(pr,gt,visible):
    raw=tolerant_statistics(pr,gt,REG,1)
    dil=cv2.dilate(pr.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    vis=raw.copy();vis[:,0]=np.bincount(REG[visible],minlength=9);vis[:,1]=np.bincount(REG[visible&dil],minlength=9)
    tp=np.count_nonzero(gt&pr)
    return raw,vis,np.array([tp,pr.sum()-tp,gt.sum()-tp],np.int32)
def deterministic():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def prep_eval(k,rows_):
    dest=ROOT/'eval_inputs'/k;dest.mkdir(parents=True,exist_ok=True)
    def one(r):
        if k=='mv6_val':
            paths=r['archive_cache']
            # Read the archived pixel-exact eval cache, with source manifest and tensor digests checked.
            receipt=ROOT/paths['receipt.json']
            assert sha(receipt)==r['cache_receipt_sha256']
            spec=json.loads(receipt.read_text());files={}
            for name in ['input_rgb.png','targets.png']:
                p=ROOT/paths[name];assert sha(p)==spec['artifacts'][name];files[name]=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
            x=files['input_rgb.png'];t=files['targets.png'];gt=np.isin(t[:,:,1],[1,2]);valid=t[:,:,2].astype(bool)
            assert valid.any() and np.all(~gt|valid)
            return x,np.packbits(gt,axis=1),np.packbits(valid,axis=1)
        x,_,_,gt,v=read_native(r)
        image=np.rint(x.transpose(1,2,0)*255).astype(np.uint8)
        assert np.array_equal(image.transpose(2,0,1).astype(np.float32)*np.float32(1/255),x)
        return image,np.packbits(gt,axis=1),np.packbits(v,axis=1)
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(rows_),64):
            p=dest/f'{i:05d}.npz'
            if p.is_file():continue
            batch=rows_[i:i+64];result=list(pool.map(one,batch));x,g,v=map(np.stack,zip(*result))
            atomic_npz(p,ids=[r['sample_id'] for r in batch],x=x,gt=g,**{('valid' if k=='mv6_val' else 'visible'):v})
    save(dest/'complete.json',dict(rows=len(rows_),manifest=sha(L/(k+'.jsonl')),shards={p.name:sha(p) for p in sorted(dest.glob('*.npz'))}))
def atomic_npz(p,**a):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    tmp.replace(p)
def main(k):
    deterministic()
    rows_=protected_rows(k)
    if k in ('confirmation','general_validation','mv6_val'):
        prep_eval(k,rows_);return
    base=load_target_model(F0,'cuda',weights='ema');assert base.checkpoint_sha256==json.loads((L/'experiment.json').read_text())['parent_sha256']
    base.model.eval()
    dest=ROOT/k/'features';dest.mkdir(parents=True,exist_ok=True)
    schema=json.loads((PILOT/'features/schema.json').read_text())
    if k=='round1':
        x=[];e=[];ids=[]
        for p in sorted((PILOT/'features').glob('shard_*.npz')):
            assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
            with np.load(p) as z:
                x.extend(feature_matrix(z,schema,COL));e.extend(feature_matrix(z,schema,ENV));ids.extend(z['ids'])
        np.testing.assert_array_equal(ids,[r['sample_id'] for r in rows_])
        x,e=np.array(x),np.array(e)
    def process(arg):
        d,pr,prob,item,idx=arg
        image,geom,rgb,gt,vis=item
        raw,coh,counts=stats(pr,gt,vis)
        if k=='round1':return x[idx],e[idx],raw,coh,counts
        xx=extract_selected_features(rgb,reduce_heads(d,prob,geom),PROFILE,UNION,marking_probability=prob)
        return xx[[UNION.index(c) for c in COL]],xx[[UNION.index(c) for c in ENV]],raw,coh,counts
    with ThreadPoolExecutor(6) as readers,ThreadPoolExecutor(4) as workers,torch.inference_mode():
        for start in range(0,len(rows_),STEPSIZE):
            p=dest/f'{start:05d}.npz'
            if p.exists():continue
            end=min(len(rows_),start+STEPSIZE);records=[]
            for j in range(start,end,8):
                batch=rows_[j:min(j+8,end)]
                items=list(readers.map(read_native,batch))
                inputs=torch.from_numpy(np.stack([item[0] for item in items])).cuda()
                drive,mark=base.model(inputs)
                probs=mark.float().softmax(1)
                pred=(probs.argmax(1)[:,12:372].cpu().numpy())
                pred=(pred==1)|(pred==2)
                dd=drive.argmax(1).cpu().numpy() if k!='round1' else [None]*len(batch)
                pp=probs.cpu().numpy() if k!='round1' else [None]*len(batch)
                records.extend(workers.map(process,zip(dd,pred,pp,items,range(j,j+len(batch)))))
            xx,ee,raw,vis,counts=map(np.stack,zip(*records))
            atomic_npz(p,ids=[r['sample_id'] for r in rows_[start:end]],x=xx,env=ee,raw=raw,visible=vis,counts=counts)
            print(k,'parent frames',end,'/',len(rows_),flush=True)
    save(dest/'complete.json',dict(rows=len(rows_),manifest=sha(L/(k+'.jsonl')),parent=base.checkpoint_sha256,columns=COL,env_columns=ENV,shards={p.name:sha(p) for p in sorted(dest.glob('*.npz'))}))
if __name__=='__main__':
    for label in sys.argv[1:]:main(label)

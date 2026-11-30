"""Extract component features before attaching GT labels; verify fixed-NN parity."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,time
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from common.bridge import load_target_model,sha256_file
from quality_estimation import component_quality as component
from quality_estimation.native import JpegNativeSamples
from quality_estimation.build_dataset import collate,worker_init
from quality_estimation.perception_identity import resolve_quality_perception
from quality_estimation.spatial_features import SpatialProfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['index','data-root','perception-release','reference-packs','dense-sources','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--keys',nargs='+');a=p.parse_args()
    if a.output.exists():raise ValueError('preserve component experiments')
    a.output.mkdir(parents=True)
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    checkpoint,identity,_=resolve_quality_perception(None,None,release=a.perception_release)
    model=load_target_model(checkpoint,torch.device('cuda'),weights='model')
    index=json.loads(a.index.read_text());references=json.loads(a.reference_packs.read_text())
    profile=SpatialProfile.load();regions=profile.native[::2,::2]
    implementation=sha256_file(Path(component.__file__))
    dense={};dense_records=[]
    needed={row['sample_id']for key in a.keys or index for row in index[key]['rows']}
    for value in json.loads(a.dense_sources.read_text()):
        path=Path(value);receipt=json.loads(path.with_suffix('.json').read_text())
        if receipt['perception_identity']!=identity or receipt['sha256']!=sha256_file(path):
            raise ValueError('dense parent identity or bytes changed')
        with np.load(path)as z:
            ids=z['ids'].tolist()
            if not needed.intersection(ids):continue
            pred,gt,pixels=z['pred_bits'],z['gt_bits'],z['input_pixel_sha256']
            for j,sid in enumerate(ids):
                if sid not in needed:continue
                entry=(pred[j],gt[j],pixels[j])
                if sid in dense and any(not np.array_equal(x,y)for x,y in zip(entry,dense[sid])):
                    raise ValueError('duplicate dense references disagree')
                dense[sid]=entry
        dense_records.append(dict(sha256=sha256_file(path)))
    schema=dict(version='near-component-quality-features-1',ordered_features=list(component.FEATURES),
        feature_groups=list(component.GROUPS),profile=profile.version,regions_sha256=profile.regions_sha256,
        count_grid_hw=[360,640],maximum_components=64,tiny_component_pixels=3,
        target='unmatched predicted-component pixel fraction, all GT retained, square radius1',
        source_implementation_sha256=implementation)
    (a.output/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    for key in a.keys or index:
        began=time.monotonic();rows=index[key]['rows'];reference_path=Path(references[key])
        rr=json.loads(reference_path.with_suffix('.json').read_text())
        if rr['sha256']!=sha256_file(reference_path)or rr['perception_identity']!=identity:
            raise ValueError('reference feature pack identity or bytes changed')
        with np.load(reference_path)as z:reference={k:z[k]for k in ['ids','input_pixel_sha256','counts','site','group','weather','hour','xy']}
        if reference['ids'].tolist()!=[r['sample_id']for r in rows]:raise ValueError('reference role membership differs')
        loader=DataLoader(JpegNativeSamples(a.data_root,rows,90),batch_size=1,num_workers=4,
            collate_fn=collate,worker_init_fn=worker_init)
        results=[]
        def one(item,probability):
            # Features and grouping see only RGB/NN output. GT is joined below.
            objects=component.extract_components(item['rgb'],probability,profile)
            truth=np.isin(item['target'][12:372],[1,2])
            mask=np.isin(probability.argmax(0),[1,2])
            pred_bits,gt_bits,pixel=dense[rows[item['index']]['sample_id']]
            if (not np.array_equal(np.packbits(mask),pred_bits)or not np.array_equal(np.packbits(truth),gt_bits)
                    or item['input_pixel_sha256']!=pixel):raise ValueError('fixed NN/RGB/GT bit parity differs')
            y,matched=component.component_FP_targets(objects,truth,1)
            counts=np.stack([np.bincount(regions[m],minlength=9)for m in [
                mask&truth,mask&~truth,~mask&truth]],1)
            return dict(X=objects.X,areas=objects.areas,y=y,matched=matched,counts=counts,
                pixel_sha256=item['pixel_sha256'],input_pixel_sha256=item['input_pixel_sha256'])
        with torch.inference_mode(),ThreadPoolExecutor(max_workers=4)as pool:
            pending=[]
            for images,items in loader:
                _,mark=model.model(images.cuda(non_blocking=True))
                probability=mark.float().softmax(1)[0,:,12:372].cpu().numpy()
                pending.append(pool.submit(one,items[0],probability))
                if len(pending)>=32:results.extend(f.result()for f in pending);pending=[]
                if(len(results)+len(pending))%250==0:print(key,len(results)+len(pending),'/',len(rows),flush=True)
            results.extend(f.result()for f in pending)
        counts=np.stack([r['counts']for r in results]);pixels=np.array([r['input_pixel_sha256']for r in results])
        if not np.array_equal(counts,reference['counts'])or not np.array_equal(pixels,reference['input_pixel_sha256']):
            raise ValueError('reference raw counts or canonical pixels differ')
        offsets=np.r_[0,np.cumsum([len(r['areas'])for r in results])]
        arrays=dict(X=np.concatenate([r['X']for r in results]),y=np.concatenate([r['y']for r in results]),
            areas=np.concatenate([r['areas']for r in results]),matched=np.concatenate([r['matched']for r in results]),
            offsets=offsets,frame_ids=reference['ids'],input_pixel_sha256=pixels,
            pixel_sha256=np.array([r['pixel_sha256']for r in results]),
            counts=counts,**{k:reference[k]for k in ['site','group','weather','hour','xy']})
        if not np.array_equal(counts[:,[6,7],:2].sum((1,2)),np.array([r['areas'].sum()for r in results])):
            raise ValueError('near predicted-pixel conservation differs')
        if sha256_file(Path(component.__file__))!=implementation:raise ValueError('component implementation changed')
        path=a.output/(key+'.npz');np.savez_compressed(path,**arrays)
        receipt=dict(version='component-feature-pack-1',rows=len(rows),components=len(arrays['areas']),
            sha256=sha256_file(path),schema_sha256=sha256_file(a.output/'schema.json'),
            index_sha256=sha256_file(a.index),reference_pack_sha256=sha256_file(reference_path),
            parent_reference_index_sha256=rr['index_sha256'],dense_sources=dense_records,
            perception_identity=identity,perception_weights='model_state_dict',JPEG_quality=90,
            feature_inputs='canonical RGB and frozen NN softmax only; GT joined after extraction',
            mask_GT_pixel_and_reference_count_parity=True,source_sha256=sha256_file(Path(__file__)),
            implementation_sha256=implementation,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
            GPU=torch.cuda.get_device_name(0),seconds=time.monotonic()-began)
        path.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('COMPLETE',key,len(rows),'images',receipt['components'],'components',receipt['seconds'],flush=True)
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'schema.json')+'\n')


if __name__=='__main__':main()

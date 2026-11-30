"""Run an offline GP/component review queue directly on an RGB-only manifest."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys
import numpy as np,torch,cv2
from common.bridge import sha256_file
from quality_estimation.offline_priority_rgb import OfflinePriorityRGB
from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import select_windows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','perception-release','RGB-manifest','data-root','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--input-transform',required=True,choices=['capture-png-jpeg90','camera-jpeg-once'])
    p.add_argument('--environment-pack',type=Path,help='GT-free RGB histogram pack extracted with the fitting NumPy version; enables exact conditional context across GPU images')
    p.add_argument('--experimental',action='store_true');p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve previous RGB review queues')
    if not a.experimental:
        acceptance=json.loads((a.bundle/'offline_acceptance.json').read_text())
        if (acceptance['accepted']is not True or acceptance['online_eligible']is not False or
            acceptance['bundle_manifest_sha256']!=sha256_file(a.bundle/'bundle_manifest.json')):
            raise ValueError('verified offline release required; research needs --experimental')
    rows=[json.loads(line)for line in a.RGB_manifest.read_text().splitlines()if line.strip()]
    if not rows or len({r['sample_id']for r in rows})!=len(rows):raise ValueError('nonempty unique RGB manifest required')
    if any(set(r)-{'sample_id','image','sha256'}for r in rows):
        raise ValueError('RGB manifest accepts only sample_id,image,sha256; no GT or simulator metadata')
    root=a.data_root.resolve();hist=None;hist_lookup=None
    if a.environment_pack:
        er=json.loads(a.environment_pack.with_suffix('.json').read_text())
        if (er['feature_sha256']!=sha256_file(a.environment_pack)or er['uses_GT']is not False or er['uses_inference']is not False):
            raise ValueError('immutable RGB-only histogram source required')
        with np.load(a.environment_pack)as z:hist={k:z[k]for k in ['ids','X','columns','input_pixel_sha256']}
        if len(np.unique(hist['ids']))!=len(hist['ids']):raise ValueError('duplicate external histogram IDs')
        hist_lookup={str(v):i for i,v in enumerate(hist['ids'])}
    model=OfflinePriorityRGB(a.bundle,a.perception_release,a.device,external_histograms=hist is not None);results=[]
    if hist is not None:
        if hist['columns'].tolist()!=model.priority.environment.hist_columns or er['numpy']!=model.environment_numpy_reference:
            raise ValueError('external RGB histogram order/numerical reference differs')
        if any(r['sample_id']not in hist_lookup for r in rows):raise ValueError('missing external RGB histogram frame')
    a.output.mkdir(parents=True)
    for i,row in enumerate(rows):
        path=(root/row['image']).resolve();path.relative_to(root)
        if sha256_file(path)!=row['sha256']:raise ValueError('source RGB changed')
        hidx=hist_lookup[row['sample_id']]if hist is not None else None
        result=model.score(path,input_transform=a.input_transform,environment_histograms=hist['X'][hidx]if hist is not None else None)
        if hist is not None and result['input_pixel_sha256']!=hist['input_pixel_sha256'][hidx]:
            raise ValueError('external RGB histograms came from different canonical pixels')
        results.append(result)
        if(i+1)%25==0:print('RGB ONLY',i+1,'/',len(rows),flush=True)
    ids=np.array([r['sample_id']for r in rows]);pred={k:np.concatenate([r['prediction'][k]for r in results])for k in results[0]['prediction']}
    mask=select_windows(ids,pred['ranking_score']);offsets=np.r_[0,np.cumsum([len(r['component_areas'])for r in results])]
    np.savez_compressed(a.output/'inputs.npz',ids=ids,
        summary_features=np.stack([r['summary_features']for r in results]),summary_columns=np.array(model.priority.columns),
        environment_features=np.stack([r['environment_features']for r in results]),environment_columns=np.array(model.priority.environment.columns),
        component_features=np.concatenate([r['component_features']for r in results]),
        component_areas=np.concatenate([r['component_areas']for r in results]),component_offsets=offsets,
        input_pixel_sha256=np.array([r['input_pixel_sha256']for r in results]),source_image_sha256=np.array([r['source_image_sha256']for r in results]),
        prediction_bits=np.stack([r['prediction_bits']for r in results]))
    np.savez_compressed(a.output/'priority.npz',ids=ids,selected=mask,**pred)
    queue=[dict(sample_id=str(sid),priority=float(value),selected=bool(take),estimated_iou=float(iou),
        RGB_cluster=int(cluster),uses_GT=False,automatic_training_admission=False)
        for sid,value,take,iou,cluster in zip(ids,pred['ranking_score'],mask,pred['estimated_iou'],pred['environment_cluster'])]
    (a.output/'queue.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in queue))
    repo=Path(__file__).resolve().parents[3];source={}
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename is None:continue
        path=Path(filename).resolve()
        try:relative=path.relative_to(repo)
        except ValueError:continue
        if path.suffix=='.py'and path.is_file():source[str(relative)]=sha256_file(path)
    receipt=dict(version='RGB-only-offline-priority-1',utc=datetime.now(timezone.utc).isoformat(),
        rows=len(rows),selected=int(mask.sum()),input_transform=a.input_transform,
        source_RGB_manifest_sha256=sha256_file(a.RGB_manifest),bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        perception_identity=model.priority.identity,uses_GT=False,uses_simulator_weather_time=False,
        experimental=a.experimental,automatic_training_admission=False,online_trigger_validated=False,
        environment_numpy_reference=model.environment_numpy_reference,environment_numpy_matches=model.environment_numpy_matches,
        external_histogram_sha256=sha256_file(a.environment_pack)if a.environment_pack else None,
        external_histogram_numpy=er['numpy']if a.environment_pack else None,
        environment_numerical_scope='Common FP references and legacy global GP scores do not use RGB cluster assignment. Conditional raw-RGB scoring requires the fitting NumPy version or a pixel-aligned external RGB-only histogram pack extracted with that version.',
        source_sha256=source,artifact_sha256={f.name:sha256_file(f)for f in a.output.iterdir()if f.is_file()},
        runtime=dict(torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,
            device=a.device,GPU=torch.cuda.get_device_name(0)if a.device.startswith('cuda')else None),
        processing_seconds_quantiles=np.quantile([r['seconds']for r in results],[.5,.95,1]).tolist())
    model.priority.verify_unchanged();model.priority.base.verify_unchanged()
    if a.environment_pack and sha256_file(a.environment_pack)!=receipt['external_histogram_sha256']:raise ValueError('external RGB histograms changed')
    if sha256_file(a.RGB_manifest)!=receipt['source_RGB_manifest_sha256']:raise ValueError('RGB manifest changed')
    for name,digest in source.items():
        if sha256_file(repo/name)!=digest:raise ValueError('RGB runtime source changed')
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'receipt.json')+'\n')
    print('RGB-ONLY QUEUE COMPLETE',len(rows),int(mask.sum()),flush=True)


if __name__=='__main__':main()

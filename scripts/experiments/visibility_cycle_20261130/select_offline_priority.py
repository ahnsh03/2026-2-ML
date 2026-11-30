"""Export a GT-free, fixed-budget offline review queue from a verified release."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.offline_priority import OfflineReviewPriority
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import PHOTO_COLUMNS
from quality_estimation.spatial_identity import validate_pack_perception
from scripts.experiments.visibility_cycle_20261130.compare_mixed_policies import select_windows


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','pack','schema','environment','components','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--experimental',action='store_true',help='Explicitly permit a research candidate without release acceptance')
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve earlier review queues')
    model=OfflineReviewPriority(a.bundle)
    if not a.experimental:
        release=read(a.bundle/'offline_acceptance.json')
        if (release['accepted']is not True or release['online_eligible']is not False or
                release['bundle_manifest_sha256']!=sha256_file(a.bundle/'bundle_manifest.json')):
            raise ValueError('verified offline acceptance required')
    receipt=read(a.pack.with_suffix('.json'));validate_pack_perception(receipt,model.identity,'model_state_dict')
    if receipt['sha256']!=sha256_file(a.pack)or receipt['schema_sha256']!=sha256_file(a.schema):
        raise ValueError('source pack/schema bytes differ')
    with np.load(a.pack)as z:
        # Deliberately no counts, target, weather, hour, or simulator metadata.
        keys=['ids','input_pixel_sha256','rgb','output','relations','uncertainty','morphology']
        data={k:z[k]for k in keys if k in z.files}
    with np.load(a.environment)as z:hist={k:z[k]for k in ['ids','input_pixel_sha256','X','columns']}
    with np.load(a.components)as z:cp={k:z[k]for k in ['frame_ids','input_pixel_sha256','X','areas','offsets']}
    for other,id_key in [(hist,'ids'),(cp,'frame_ids')]:
        if not np.array_equal(data['ids'],other[id_key])or not np.array_equal(data['input_pixel_sha256'],other['input_pixel_sha256']):
            raise ValueError('offline inputs are not frame/pixel aligned')
    if hist['columns'].tolist()!=model.environment.hist_columns:raise ValueError('RGB histogram columns differ')
    cr=read(a.components.with_suffix('.json'))
    if cr['perception_identity']!=model.identity or cr['sha256']!=sha256_file(a.components):
        raise ValueError('component source identity/bytes differ')
    schema=read(a.schema);environment=np.c_[hist['X'],data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
    pred=model.predict(feature_matrix(data,schema,model.columns),environment,components=cp)
    selected=select_windows(data['ids'],pred['ranking_score'])
    a.output.mkdir(parents=True)
    np.savez_compressed(a.output/'priority.npz',ids=data['ids'],selected=selected,**pred)
    records=[dict(sample_id=str(sid),priority=float(score),selected=bool(take),
        estimated_iou=float(iou),RGB_cluster=int(cluster),automatic_training_admission=False)
        for sid,score,take,iou,cluster in zip(data['ids'],pred['ranking_score'],selected,pred['estimated_iou'],pred['environment_cluster'])]
    (a.output/'queue.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in records))
    report=dict(version='offline-review-queue-1',rows=len(records),selected=int(selected.sum()),
        rule='100-frame windows, ceil(10%), seeded audit included; preserve source order',
        inference_uses_GT=False,inference_uses_simulator_weather_time=False,
        experimental=a.experimental,online_trigger_validated=False,automatic_training_admission=False,
        bundle_manifest_sha256=sha256_file(a.bundle/'bundle_manifest.json'),
        source_sha256={name:sha256_file(getattr(a,name))for name in ['pack','schema','environment','components']},
        implementation_sha256=sha256_file(Path(__file__)))
    (a.output/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'_SUCCESS').write_text(sha256_file(a.output/'receipt.json')+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

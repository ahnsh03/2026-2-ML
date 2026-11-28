"""Index recorded original JPEGs for later feature extraction and GT annotation.

No image copies or ground-truth masks are made. Recorder arrivals and ROS
headers are retained verbatim; coarse SDK context is not exposure-aligned GT.
"""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np
from common.bridge import sha256_file
from .image_io import decoded_pixel_sha256,resolve_input
from .camera_udp import atomic_json,utc


def read(path):return json.loads(Path(path).read_text())


def export(session,output):
    session=Path(session).resolve();output=Path(output)
    if output.exists()or output.with_suffix('.receipt.json').exists():raise ValueError('preserve an existing candidate index')
    if not(session/'archive/receiver_done.json').exists():raise ValueError('stop the receiver before indexing recorded clips')
    archive=read(session/'archive/archive.json');context=read(session/'review/context.json')
    policy=read(session/'event_policy.json')
    if sha256_file(session/'event_policy.json')!=context['event_policy_sha256']:
        raise ValueError('session recording policy changed')
    identity=context['perception_identity'];bundle=context['bundle_manifest_sha256']['primary']
    if policy['perception_checkpoint_sha256']!=identity['checkpoint_sha256']or policy['bundle_manifest_sha256']!=bundle:
        raise ValueError('recorded perception/review identity differs')
    test_only=bool(policy.get('test_only')or(session/'CONTROLLED_FIXTURE.json').exists())
    captured={};sources={};occurrences=0
    for folder in sorted((session/'archive/events').glob('episode_*')):
        if not(folder/'clip.json').exists():raise ValueError('incomplete event clip; wait for receiver close')
        clip=read(folder/'clip.json');manifest=folder/'frames.jsonl'
        rows=[json.loads(v)for v in manifest.read_text().splitlines()]
        if len(rows)!=clip['frames']:raise ValueError('clip inventory differs')
        for trigger in clip['triggers']:
            if(trigger['context']['perception_checkpoint_sha256']!=identity['checkpoint_sha256']
               or trigger['context']['bundle_manifest_sha256']!=bundle):raise ValueError('event/model identity differs')
        for index,row in enumerate(rows):
            path=resolve_input(folder,row['image']);raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']or len(raw)!=row['bytes']:
                raise ValueError('original event JPEG changed')
            if not raw.startswith(b'\xff\xd8'):raise ValueError('expected original JPEG data')
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(720,1280,3):raise ValueError('recorded front-camera geometry differs')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);pixel=decoded_pixel_sha256(rgb)
            fields=['receiver_elapsed_seconds','received_utc','ros_header_seq','ros_frame_id','ros_stamp_seconds','ros_stamp_nanoseconds']
            metadata={key:row[key]for key in fields}
            key=json.dumps([archive['archive_id'],row['sha256'],metadata],sort_keys=True,separators=(',',':'))
            sample='event_rgb_'+hashlib.sha256(key.encode()).hexdigest()[:32]
            occurrence=dict(episode=folder.name,frame_index=index,clip_end_reason=clip['reason'])
            if sample in captured:captured[sample]['clip_occurrences'].append(occurrence)
            else:captured[sample]=dict(sample_id=sample,image=str(path.relative_to(session)),view='front',
                expected_sha256=dict(rgb=row['sha256']),pixel_sha256=pixel,width=1280,height=720,
                source_role='recorded_online_RGB',adaptation_role='candidate_pool',
                captured_perception_identity=identity,captured_bundle_manifest_sha256=bundle,
                recording_policy_sha256=context['event_policy_sha256'],label_status='awaiting_ground_truth',
                admission_approved=False,uses_ground_truth=False,test_only=test_only,
                duplicate_content_group=pixel,clip_occurrences=[occurrence],**metadata)
            occurrences+=1
        sources[str(manifest.relative_to(session))]=sha256_file(manifest)
        sources[str((folder/'clip.json').relative_to(session))]=sha256_file(folder/'clip.json')
    # All source verification finishes before publishing the new index.
    pixels={}
    for row in captured.values():pixels[row['pixel_sha256']]=pixels.get(row['pixel_sha256'],0)+1
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x')as stream:
        for row in captured.values():stream.write(json.dumps(row,allow_nan=False)+'\n')
    report=dict(version='recorded-event-rgb-index-1',created_utc=utc(),rows=len(captured),
        source_frame_occurrences=occurrences,exact_capture_duplicates_collapsed=occurrences-len(captured),
        identical_pixel_groups_across_distinct_captures=sum(v>1 for v in pixels.values()),
        test_only=test_only,source_manifest_sha256=sources,manifest_sha256=sha256_file(output),
        archive_context_sha256=sha256_file(session/'archive/archive.json'),
        review_context_sha256=sha256_file(session/'review/context.json'),source_sha256=sha256_file(Path(__file__)),
        image_paths_relative_to='SESSION',original_files_modified=False,images_copied=0,
        automatic_training_admission=False,GT_masks_created=False,simulator_context_used_as_GT=False,
        scope='RGB reprocessing/annotation queue only. Distinct captures with identical pixels retain their own metadata and a common duplicate-content group; group/deduplicate before dataset splitting. Valid GT and explicit admission are required before training.')
    atomic_json(output.with_suffix('.receipt.json'),report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(export(a.session,a.output),allow_nan=False))


if __name__=='__main__':main()

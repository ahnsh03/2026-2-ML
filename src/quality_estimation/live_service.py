"""Bounded JPEG-in / GP-review-out GPU service. Never stores incoming RGB."""
from pathlib import Path
import argparse
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from importlib.metadata import version as package_version
import re
import sys
import threading
import time
import uuid

import cv2
import numpy as np
import torch

from camera_semantic_perception.geometry import letterbox_bgr
from common.bridge import sha256_file,git_head
from .camera_udp import jpeg_size, utc
from .image_io import decoded_pixel_sha256
from .label_acquisition import PlannedLabelHistory
from .roi10 import reduce_heads
from .selected_region_features import extract_selected_features
from .shadow_worker import PersistentReviewScorer


class LiveGPScorer:
    def __init__(self,release,bundle,device='cuda',*,scene_monitor=False):
        self.scorer=PersistentReviewScorer(release,{'primary':bundle},device)
        self.review=self.scorer.reviews['primary']
        from .joint_review import JointReview
        self.joint_display = isinstance(self.review, JointReview)
        self.scene_monitor = None
        if scene_monitor and not self.joint_display:
            from .joint_scene_monitor import JointSceneMonitor
            self.scene_monitor = JointSceneMonitor(self.scorer.device)
        if self.review.kind!='GP' or self.review.error_kind!='GP':
            raise ValueError('the live default requires both quality and review GP models')
        if self.review.policy['mode']not in['supported_utility','conditional_iou'] or self.review.policy['beta']!=0:
            raise ValueError('live review requires GP posterior means; uncertainty has a separate GT-audit budget')
        self.histories=OrderedDict()
        self.pending=OrderedDict()
        root=Path(__file__).resolve().parents[2]
        # Hash the repository modules actually imported by this scorer, including
        # the vendored neural architecture and shared preprocessing. Paths are
        # repository-relative so the receipt is safe to share and replay.
        files={}
        for module in list(sys.modules.values()):
            source=getattr(module,'__file__',None)
            if source is None:continue
            path=Path(source).resolve()
            try:relative=str(path.relative_to(root))
            except ValueError:continue
            if path.suffix=='.py'and path.is_file():files[relative]=sha256_file(path)
        self.context=dict(version='live-gp-service-1',started_utc=utc(),
            code_git_head=git_head(root),python=sys.version.split()[0],scipy=package_version('scipy'),
            service_instance_id=uuid.uuid4().hex,
            perception_identity=self.scorer.identity,bundle_manifest_sha256=self.scorer.bundle_hashes['primary'],
            perception_release=Path(release).name,bundle_name=Path(bundle).parent.name,
            quality_columns=len(self.review.quality_columns),review_columns=len(self.review.error_columns),
            review_policy=self.review.policy,review_policy_sha256=sha256_file(Path(bundle)/'policy.json'),
            review_target_names=self.review.error_names,
            review_target_definition_sha256=self.review.spec.get('review_target_definition_sha256'),
            contextual_review_enabled=self.review.conditioning is not None,
            review_context_grouping=(self.review.iou_conditioning['grouping']if self.review.iou_conditioning else
                self.review.conditioning['grouping']if self.review.conditioning else None),
            conditional_iou_enabled=self.review.iou_conditioning is not None,
            environment_kind=self.review.environment.spec['version'],
            environment_manifest_sha256=sha256_file(Path(bundle)/'environment/environment_manifest.json'),
            conditional_iou_sha256=sha256_file(Path(bundle)/self.review.spec['conditional_iou_file'])if self.review.iou_conditioning else None,
            source_union_columns=len(self.scorer.columns),device=str(self.scorer.device),
            gpu=torch.cuda.get_device_name(self.scorer.device)if self.scorer.device.type=='cuda'else None,
            torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,
            implementation_sha256=dict(sorted(files.items())),
            numerical_execution=dict(cuda=torch.version.cuda,
                capability=list(torch.cuda.get_device_capability(self.scorer.device))if self.scorer.device.type=='cuda'else None,
                cudnn=torch.backends.cudnn.version(),deterministic_cudnn=True,TF32=False,
                torch_threads=torch.get_num_threads(),batch_size=1),
            uses_ground_truth=False,stores_received_RGB=False,emits_vehicle_commands=False,
            automatic_training_admission=False,acquisition='conditional quality-GP label information; pending labels are hypothetical until offline GT',
            acquisition_state_scope='per monitor session; starts with zero planned anchors')

        if self.joint_display:
            self.context['scene_monitor_sha256'] = self.scorer.bundle_hashes['primary']
        elif self.scene_monitor is not None:
            self.context['scene_monitor_sha256'] = self.scene_monitor.identity

    def history(self,session_id):
        if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}',session_id):raise ValueError('invalid monitor session identifier')
        if session_id not in self.histories:
            self.histories[session_id]=PlannedLabelHistory(self.review.model,maximum_pending=16)
            while len(self.histories)>4:self.histories.popitem(last=False)
        return self.histories[session_id]

    @torch.inference_mode()
    def score(self,data,source_id,session_id='startup_fixture'):
        if len(data)>2*1024**2 or jpeg_size(data)!=(1280,720):
            raise ValueError('front JPEG must be bounded and exactly1280x720')
        started=time.monotonic()
        bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=(720,1280,3):raise ValueError('invalid front RGB decode')
        image,geometry=letterbox_bgr(bgr,(384,640))
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        tensor=torch.from_numpy(image[None]).to(self.scorer.device)
        drive,mark=self.scorer.perception.model(tensor)
        drivable=drive.argmax(1).cpu().numpy()[0]
        probabilities=mark.float().softmax(1).cpu().numpy()[0]
        features=extract_selected_features(rgb,reduce_heads(drivable,probabilities,geometry),
            self.review.profile,self.scorer.columns,marking_probability=probabilities)[None]
        x=self.scorer.take(features,self.review.columns)
        env=self.scorer.take(features,self.review.environment.columns)
        pred={k:v[0].tolist()for k,v in self.review.predict(x,env).items()}
        # New context bundles expose the same already-computed raw means.
        # Preserve the historical prediction schema for old offline bundles.
        if 'raw_error_task_mean'not in pred:
            raw_error,_=self.review.errors.predict(x[:,self.review.error_take],observation=False)
            pred['raw_error_task_mean']=raw_error[0].tolist()
        quality=x[0,self.review.quality_take]
        acquisition=self.history(session_id).preview(quality)
        acquisition['session_id']=session_id
        self.pending[(session_id,source_id)]=quality.copy()
        while len(self.pending)>64:self.pending.popitem(last=False)
        mask=probabilities.argmax(0)[12:372].astype(np.uint8)
        ok,encoded=cv2.imencode('.png',mask,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:raise RuntimeError('cannot encode debug model-output mask')
        import hashlib
        scene = {}
        mask_png = base64.b64encode(encoded.tobytes()).decode('ascii')
        if self.joint_display:
            scene['scene_review'] = dict(estimated_iou=pred['estimated_iou'], cutoff=pred['effective_predicted_IoU_cutoff'],
                appearance_group=pred['environment_cluster'], outside_reference=pred['environment_ood'],
                review_candidate=pred['quality_below_cutoff'], priority_percentile=pred['priority_percentile'],
                error_means=pred['raw_error_task_mean'], weighted_error=pred['utility_raw_mean'],
                quality_latent_sd=pred['quality_latent_sd'], marking_class_mask_png=mask_png)
        elif self.scene_monitor is not None:
            try:
                scene['scene_review'] = self.scene_monitor.score(tensor, rgb, geometry)
            except (ValueError, RuntimeError, cv2.error) as exc:
                # A display-only prediction must never suppress a valid recorder decision.
                scene['scene_review_error'] = type(exc).__name__
        return dict(**scene, version='live-gp-prediction-1',source_id=source_id,rgb_sha256=hashlib.sha256(data).hexdigest(),
            service_instance_id=self.context['service_instance_id'],
            pixel_sha256=decoded_pixel_sha256(rgb),prediction=pred,acquisition=acquisition,
            feature_vector=features[0].tolist(),ordered_features=self.scorer.columns,
            marking_class_mask_png=mask_png,
            service_seconds=time.monotonic()-started,completed_utc=utc(),
            perception_identity=self.scorer.identity,bundle_manifest_sha256=self.scorer.bundle_hashes['primary'],
            uses_ground_truth=False,automatic_training_admission=False)

    def commit(self,source_id,session_id):
        key=(session_id,source_id)
        if key not in self.pending:raise ValueError('acquisition source expired or was never scored')
        history=self.history(session_id)
        committed=history.commit(source_id,self.pending[key])
        return dict(recorded_anchor_committed=committed,pending_GT_labels=len(history.ids),
                    GT_labels_observed=False,changes_predictive_mean=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,help='Pinned online manifest; preferred for deployed containers')
    p.add_argument('--perception-release',type=Path)
    p.add_argument('--bundle',type=Path)
    p.add_argument('--scene-monitor', action='store_true', help='Enable the legacy companion display for archival runtimes; the cumulative GP supplies its own HUD')
    p.add_argument('--device',default='cuda')
    p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,default=8081)
    a=p.parse_args()
    if a.runtime:
        if a.perception_release or a.bundle:raise ValueError('choose a runtime manifest or explicit research artifacts')
        from .event_runtime import event_runtime
        _,paths=event_runtime(a.runtime)
        a.perception_release=paths['perception_release'];a.bundle=paths['review_root']/'primary'
    elif not a.perception_release or not a.bundle:
        p.error('a pinned runtime or both explicit artifacts are required')
    scorer=LiveGPScorer(a.perception_release,a.bundle,a.device,scene_monitor=a.scene_monitor)
    example=Path(__file__).resolve().parents[2]/'models/examples'
    row=json.loads((example/'rgb.jsonl').read_text().splitlines()[0])
    fixture=cv2.imread(str(example/row['image']))
    ok,jpeg=cv2.imencode('.jpg',fixture,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise RuntimeError('cannot prepare the declared startup fixture')
    scorer.score(jpeg.tobytes(),'startup_warmup')
    lock=threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,code,value):
            data=json.dumps(value,allow_nan=False).encode()
            self.send_response(code);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)

        def do_GET(self):
            if self.path!='/health':self.reply(404,dict(error='unknown route'));return
            with lock:
                value=dict(ready=True,context=scorer.context,pending_GT_anchors=sum(len(h.ids)for h in scorer.histories.values()))
            self.reply(200,value)

        def do_POST(self):
            if not lock.acquire(blocking=False):self.reply(429,dict(error='scorer busy; use latest-frame queue'));return
            try:
                self.connection.settimeout(3.)
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2*1024**2:raise ValueError('bounded content length required')
                body=self.rfile.read(size)
                if len(body)!=size:raise ValueError('incomplete request')
                if self.path=='/score':
                    source=self.headers.get('X-Source-Id','')
                    if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}',source):raise ValueError('invalid source identifier')
                    session=self.headers.get('X-Session-Id','')
                    if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}',session):raise ValueError('invalid monitor session identifier')
                    result=scorer.score(body,source,session)
                elif self.path in ['/commit-label','/commit-audit']:
                    request=json.loads(body)
                    if request.get('recording_accepted')is not True:raise ValueError('commit requires an actually accepted recording')
                    result=scorer.commit(request['source_id'],request['session_id'])
                else:self.reply(404,dict(error='unknown route'));return
                self.reply(200,result)
            except (ValueError,KeyError,json.JSONDecodeError)as exc:
                self.reply(400,dict(error=type(exc).__name__,message=str(exc)))
            except Exception as exc:
                self.reply(503,dict(error=type(exc).__name__,message='inference failed; no recording decision issued'))
            finally:lock.release()

    server=ThreadingHTTPServer((a.host,a.port),Handler)
    server.daemon_threads=True
    print(json.dumps(dict(status='ready',context=scorer.context),allow_nan=False),flush=True)
    try:server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:pass
    finally:server.server_close();scorer.review.verify_unchanged()


if __name__=='__main__':main()

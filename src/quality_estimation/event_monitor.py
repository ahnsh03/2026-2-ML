"""Transport-independent event-only RGB recording and independent GT audits.

Idle frames and predictions stay in RAM. Only triggered clips and their
prediction anchors are appended to disk; the small status file is overwritten.
"""
from pathlib import Path
from collections import deque
import hashlib
import json
import math
import threading
import time
import uuid

from .camera_udp import atomic_json, utc
from .event_recording import ClipRecorder, ReviewTrigger, recording_priority
from .label_acquisition import AuditTrigger


class EventOnlyMonitor:
    def __init__(self,output,service_context,recording_policy,audit_policy,review_policy,
                 *,minimum_free_bytes=20*1024**3,maximum_bytes=2*1024**3,enable_gt_audit=False):
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=False)
        (self.output/'archive').mkdir();(self.output/'review').mkdir()
        self.context=dict(service_context)
        self.recording_policy=dict(recording_policy)
        self.audit_policy=dict(audit_policy)
        if type(enable_gt_audit)is not bool:raise ValueError('GT-audit recording must be explicitly enabled as a boolean')
        self.audit_enabled=enable_gt_audit and audit_policy.get('enabled',True)
        self.review_policy=dict(review_policy)
        self.identity=service_context['perception_identity']
        self.bundle=service_context['bundle_manifest_sha256']
        if (recording_policy['perception_checkpoint_sha256']!=self.identity['checkpoint_sha256']
                or recording_policy['bundle_manifest_sha256']!=self.bundle
                or audit_policy['bundle_manifest_sha256']!=self.bundle
                or audit_policy['perception_checkpoint_sha256']!=self.identity['checkpoint_sha256']):
            raise ValueError('service and both event policies must bind the same model pair')
        if service_context.get('review_policy_sha256') is not None and (
                recording_policy.get('review_policy_sha256')!=service_context['review_policy_sha256']):
            raise ValueError('recording score calibration differs from the service review policy')
        self.recording_context=dict(perception_checkpoint_sha256=self.identity['checkpoint_sha256'],
                                    bundle_manifest_sha256=self.bundle)
        self.failure_gate=ReviewTrigger(recording_policy,self.recording_context)
        self.audit_gate=AuditTrigger(audit_policy)
        self.continuous=recording_policy.get('continuous_failure_recording')is True
        self.exit_score=float(recording_policy.get('exit_score',self.failure_gate.threshold*.8))
        self.exit_required=recording_policy.get('exit_consecutive_frames',3)
        if self.continuous and(not math.isfinite(self.exit_score)or not 0<=self.exit_score<self.failure_gate.threshold
                or type(self.exit_required)is not int or self.exit_required<1):
            raise ValueError('continuous event recording needs a lower finite exit score and clear-frame count')
        self.failure_active=False;self.clear_hits=0;self.continuations=0;self.pending_commits=deque()
        self.lock=threading.RLock();self.started=time.monotonic();self.archive_id='event_'+uuid.uuid4().hex
        self.recorder=ClipRecorder(self.output/'archive/events',minimum_free_bytes=minimum_free_bytes,
                                   maximum_bytes=maximum_bytes)
        self.latest=None;self.last_prediction=None;self.prediction_source=None
        self.received=0;self.received_callbacks=0;self.latest_slot_overwrites=0
        self.scored=0;self.failures=0;self.audit_requests=0;self.stale=0
        self.closed=False;self.last_error=None;self.latencies=[]
        self.events=(self.output/'review/triggers.jsonl').open('x',buffering=1)
        self.anchors=(self.output/'review/predictions.jsonl').open('x',buffering=1)
        self.commit_log=(self.output/'review/acquisition_commits.jsonl').open('x',buffering=1)
        atomic_json(self.output/'event_policy.json',recording_policy)
        atomic_json(self.output/'exploration_policy.json',audit_policy)
        atomic_json(self.output/'archive/archive.json',dict(archive_id=self.archive_id,
            schema='camera-rgb-events-only-1',transport='ros1_compressed_image',camera='front',
            width=1280,height=720,capture_hz=0,started_utc=utc(),
            storage='idle RGB in bounded RAM ring; only triggered clips on disk',
            original_jpeg_preserved=True,uses_ground_truth=False,emits_vehicle_commands=False))
        atomic_json(self.output/'review/context.json',dict(schema='event-only-review-1',
            service_context=service_context,perception_identity=self.identity,
            observer_implementation_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ['event_monitor.py','ros_event_monitor.py','label_acquisition.py','event_recording.py']},
            bundle_manifest_sha256={'primary':self.bundle},
            event_policy_sha256=hashlib.sha256((self.output/'event_policy.json').read_bytes()).hexdigest(),
            exploration_policy_sha256=hashlib.sha256((self.output/'exploration_policy.json').read_bytes()).hexdigest(),
            uses_ground_truth=False,automatic_training_admission=False,
            GT_audit_recording_enabled=self.audit_enabled,
            review_score_is_probability=False,idle_prediction_history_saved=False))

    def observe(self,data,metadata,elapsed=None):
        elapsed=time.monotonic()-self.started if elapsed is None else elapsed
        with self.lock:
            if self.closed:return
            self.received+=1
            source_id=self.archive_id+'_'+str(self.received).zfill(9)
            meta=dict(metadata,source_id=source_id)
            self.recorder.observe(data,meta,elapsed)
            if self.recorder.last_sample==elapsed:
                self.latest=dict(source_id=source_id,data=bytes(data),metadata=meta,elapsed=elapsed)

    def latest_frame(self):
        with self.lock:return self.latest

    def tick(self,elapsed=None):
        elapsed=time.monotonic()-self.started if elapsed is None else elapsed
        with self.lock:
            if self.recorder.active and elapsed>self.recorder.active['until']:
                self.recorder._finish('post_window_complete')
            if self.continuous and self.failure_active and self.prediction_source is not None:
                if elapsed-self.prediction_source['elapsed']>2:
                    self.failure_active=False;self.clear_hits=0;self.failure_gate.hits=0
                elif self.recorder.active is None and self.recorder.stopped_reason is None:
                    event=self._continuation(self.last_prediction,self.prediction_source)
                    self._record(event,self.last_prediction,self.prediction_source,elapsed,continuation=True)

    def _continuation(self,response,source):
        return dict(version='rgb-review-trigger-1',sample_id=source['source_id'],created_utc=utc(),
            reason='ongoing_predicted_error_review',score=float(response['prediction']['review_score']),
            entry_score=self.failure_gate.threshold,score_is_probability=False,context=self.recording_context,
            uses_ground_truth=False,automatic_training_admission=False,
            metadata=dict(recording_purpose='predicted_error_review_continuation',
                source_received_utc=source['metadata']['received_utc'],source_rgb_sha256=response['rgb_sha256'],
                estimated_iou=response['prediction']['estimated_iou']))

    def _record(self,event,response,source,elapsed,*,audit=False,continuation=False):
        accepted=self.recorder.trigger(event,elapsed)
        self.events.write(json.dumps(dict(event=event,recording_accepted=accepted),allow_nan=False)+'\n')
        if accepted:
            self.anchors.write(json.dumps(dict(source=source['metadata'],receiver_elapsed_seconds=source['elapsed'],
                response=response,event=event),allow_nan=False)+'\n')
            self.pending_commits.append(dict(source_id=source['source_id']))
            if audit:self.audit_gate.recorded(elapsed);self.audit_requests+=1
            elif continuation:self.continuations+=1
            else:self.failures+=1
        return dict(accepted=accepted,audit=audit,continuation=continuation,source_id=source['source_id'],event=event)

    def next_label_commit(self):
        with self.lock:return self.pending_commits[0]if self.pending_commits else None

    def label_commit_finished(self,source_id,result,*,failed=False):
        with self.lock:
            if not self.pending_commits or self.pending_commits[0]['source_id']!=source_id:
                raise ValueError('acquisition acknowledgment order differs')
            if not failed and(result.get('GT_labels_observed')is not False or result.get('changes_predictive_mean')is not False):
                raise ValueError('label planning acknowledgment must not claim observed GT or an online model update')
            self.pending_commits.popleft()
            self.commit_log.write(json.dumps(dict(utc=utc(),source_id=source_id,result=result,failed=failed),allow_nan=False)+'\n')

    def accept(self,response,source,elapsed=None):
        elapsed=time.monotonic()-self.started if elapsed is None else elapsed
        with self.lock:
            if self.closed:return None
            if (response.get('source_id')!=source['source_id']
                    or response['perception_identity']!=self.identity
                    or response['bundle_manifest_sha256']!=self.bundle
                    or response['rgb_sha256']!=hashlib.sha256(source['data']).hexdigest()):
                raise ValueError('live result changed source/model identity')
            if self.context.get('service_instance_id')is not None and response.get('service_instance_id')!=self.context['service_instance_id']:
                raise ValueError('GP service restarted; start a new monitor session for explicit acquisition state')
            if elapsed-source['elapsed']>2 or elapsed<source['elapsed']:
                self.stale+=1;return None
            pred=response['prediction'];acq=response['acquisition']
            if acq.get('session_id',self.output.name)!=self.output.name:
                raise ValueError('GT-acquisition state belongs to another monitor session')
            for name in ['estimated_iou','quality_predictive_scale','interval90_lower','interval90_upper','review_score']:
                if not math.isfinite(float(pred[name])):raise ValueError('nonfinite live prediction')
            if not 0<=pred['interval90_lower']<=pred['interval90_upper']<=1:
                raise ValueError('invalid live quality interval')
            self.scored+=1;self.last_prediction=response;self.prediction_source=source
            self.latencies.append(elapsed-source['elapsed'])
            self.latencies=self.latencies[-2000:]
            score=recording_priority(pred,self.review_policy)
            event=None;continuation=False
            was_active=self.continuous and self.failure_active
            if was_active:
                self.clear_hits=self.clear_hits+1 if score<self.exit_score else 0
                if self.clear_hits>=self.exit_required:
                    self.failure_active=False;self.clear_hits=0;self.failure_gate.hits=0
                elif self.recorder.active is not None:
                    self.recorder.active['until']=min(elapsed+self.recorder.post,
                        self.recorder.active['start']+self.recorder.max_clip-self.recorder.pre)
                elif self.recorder.stopped_reason is None:
                    event=self._continuation(response,source);continuation=True
            else:
                event=self.failure_gate.update(source['source_id'],score,elapsed,
                metadata=dict(estimated_iou=pred['estimated_iou'],error_task_scores=pred['error_task_scores'],
                    error_task_names=self.context.get('review_target_names'),
                    contextual_review_enabled=pred.get('contextual_review_enabled',False),
                    contextual_entry_raw=pred.get('contextual_entry_raw'),
                    contextual_reference_used=pred.get('contextual_reference_used',False),
                    conditional_iou_enabled=pred.get('conditional_iou_enabled',False),
                    effective_predicted_IoU_cutoff=pred.get('effective_predicted_IoU_cutoff'),
                    IoU_reference_used=pred.get('IoU_reference_used',False),
                    IoU_reference_kind=pred.get('IoU_reference_kind'),
                    IoU_reference_grouping=pred.get('IoU_reference_grouping'),
                    IoU_reference_group=pred.get('IoU_reference_group'),
                    quality_gate_request=pred.get('quality_gate_request',False),
                    quality_below_cutoff=pred.get('quality_below_cutoff',False),
                    GP_corroboration_required=pred.get('GP_corroboration_required',False),
                    GP_corroboration_request=pred.get('GP_corroboration_request',False),
                    GP_guard_request=pred.get('GP_guard_request',False),
                    GP_guard_kind=pred.get('GP_guard_kind'),
                    GP_near_guard_cutoff=pred.get('GP_near_guard_cutoff'),
                    GP_offroad_guard_cutoff=pred.get('GP_offroad_guard_cutoff'),
                    review_request_basis=pred.get('review_request_basis'),
                    environment_manifest_sha256=self.context.get('environment_manifest_sha256'),
                    environment_appearance=pred.get('environment_appearance'),
                    environment_ood=pred.get('environment_ood'),
                    environment_cluster=pred.get('environment_cluster'),
                    quality_predictive_scale=pred['quality_predictive_scale'],
                    source_received_utc=source['metadata']['received_utc'],
                    source_rgb_sha256=response['rgb_sha256'],recording_purpose='predicted_error_review'))
                if event is not None and self.continuous:self.failure_active=True
            is_audit=False
            if (event is None and not self.failure_active and self.recorder.active is None and self.audit_enabled
                    and self.audit_gate.offer(source['source_id'],acq['information_gain_nats'],elapsed)):
                event=dict(version='rgb-review-trigger-1',sample_id=source['source_id'],created_utc=utc(),
                    reason='uncertainty_GT_audit',score=acq['information_gain_nats'],
                    entry_score=self.audit_gate.threshold,score_is_probability=False,
                    context=self.recording_context,uses_ground_truth=False,automatic_training_admission=False,
                    metadata=dict(recording_purpose='GT_label_acquisition_not_failure',acquisition=acq,
                        estimated_iou=pred['estimated_iou'],source_received_utc=source['metadata']['received_utc'],
                        source_rgb_sha256=response['rgb_sha256']))
                is_audit=True
            if event is not None:
                return self._record(event,response,source,elapsed,audit=is_audit,continuation=continuation)
            return None

    def status(self):
        with self.lock:
            pred=self.last_prediction['prediction']if self.last_prediction else None
            latency=sorted(self.latencies)
            latency_summary=dict(samples=len(latency),maximum_retained_samples=2000,
                scope='Last accepted predictions; receiver arrival to result acceptance, excludes camera exposure and rejected/stale requests.',
                percentile_estimator='lower order statistic at floor((n-1)*q)',
                p50=latency[int((len(latency)-1)*.5)]if latency else None,
                p95=latency[int((len(latency)-1)*.95)]if latency else None,
                maximum=max(latency)if latency else None)
            return dict(version='event-only-monitor-status-1',updated_utc=utc(),
                scene_monitor_sha256=self.context.get('scene_monitor_sha256'),
                scene_review={k: v for k, v in ((self.last_prediction or {}).get('scene_review') or {}).items()
                              if k != 'marking_class_mask_png'} or None,
                scene_review_error=(self.last_prediction or {}).get('scene_review_error'),
                perception_release=self.context.get('perception_release','research'),
                quality_columns=self.context.get('quality_columns'),review_columns=self.context.get('review_columns'),
                realized_inference_hz=self.scored/max(time.monotonic()-self.started,1e-6),
                recording=self.recorder.active is not None,episodes=self.recorder.episodes,
                recording_purposes=sorted({e['metadata'].get('recording_purpose','review')
                    for e in self.recorder.active['triggers']})if self.recorder.active else[],
                received_messages=self.received_callbacks,ingested_frames=self.received,
                latest_slot_overwrites=self.latest_slot_overwrites,scored_frames=self.scored,
                failure_review_requests=self.failures,GT_audit_requests=self.audit_requests,
                GT_audit_recording_enabled=self.audit_enabled,
                predicted_failure_episode_active=self.failure_active,continuation_segments=self.continuations,
                acquisition_commits_pending=len(self.pending_commits),
                event_raw_bytes=self.recorder.total,RAM_ring_bytes=self.recorder.ring_size,
                idle_RGB_files_written=0,stale_predictions_rejected=self.stale,
                source_to_prediction_latency_seconds=latency_summary,
                recording_blocked_reason=self.recorder.stopped_reason,last_error=self.last_error,
                estimated_iou=pred['estimated_iou']if pred else None,
                quality_interval90=[pred['interval90_lower'],pred['interval90_upper']]if pred else None,
                predicted_review_score=pred['review_score']if pred else None,
                contextual_review_enabled=pred.get('contextual_review_enabled',False)if pred else False,
                contextual_entry_raw=pred.get('contextual_entry_raw')if pred else None,
                contextual_reference_used=pred.get('contextual_reference_used',False)if pred else False,
                conditional_iou_enabled=pred.get('conditional_iou_enabled',False)if pred else False,
                effective_predicted_IoU_cutoff=pred.get('effective_predicted_IoU_cutoff')if pred else None,
                IoU_reference_used=pred.get('IoU_reference_used',False)if pred else False,
                IoU_reference_kind=pred.get('IoU_reference_kind')if pred else None,
                IoU_reference_grouping=pred.get('IoU_reference_grouping')if pred else None,
                IoU_reference_group=pred.get('IoU_reference_group')if pred else None,
                quality_gate_request=pred.get('quality_gate_request',False)if pred else False,
                quality_below_cutoff=pred.get('quality_below_cutoff',False)if pred else False,
                GP_corroboration_required=pred.get('GP_corroboration_required',False)if pred else False,
                GP_corroboration_request=pred.get('GP_corroboration_request',False)if pred else False,
                GP_guard_request=pred.get('GP_guard_request',False)if pred else False,
                GP_guard_kind=pred.get('GP_guard_kind')if pred else None,
                review_request_basis=pred.get('review_request_basis')if pred else None,
                environment_appearance=pred.get('environment_appearance')if pred else None,
                review_context_grouping=self.context.get('review_context_grouping'),
                environment_cluster=pred.get('environment_cluster')if pred else None,
                appearance_bin=pred.get('appearance_bin')if pred else None,
                environment_ood=pred.get('environment_ood')if pred else None,
                review_target_names=self.context.get('review_target_names'),
                review_utility_weights=self.review_policy.get('utility_weights'),
                recording_entry_score=self.failure_gate.threshold,
                source_age_seconds=(time.monotonic()-self.started-self.prediction_source['elapsed'])if self.prediction_source else None,
                uses_ground_truth=False,automatic_training_admission=False,emits_vehicle_commands=False)

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;self.recorder.close();self.events.close();self.anchors.close();self.commit_log.close()
            status=self.status()
            status.update(status='stopped',elapsed_seconds=time.monotonic()-self.started)
            atomic_json(self.output/'status.json',status)
            atomic_json(self.output/'archive/receiver_done.json',status)
            atomic_json(self.output/'review/status.json',status)

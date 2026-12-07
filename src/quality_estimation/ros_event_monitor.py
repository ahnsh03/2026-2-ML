"""ROS1 manual-wheel observer with RAM-only idle RGB and a browser debug HUD."""
from pathlib import Path
import base64
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import threading
import time
import urllib.request
from urllib.error import HTTPError
import uuid

import cv2
import numpy as np

from .camera_udp import atomic_json,jpeg_size,utc
from .event_monitor import EventOnlyMonitor
from common.bridge import sha256_file


def get_json(url,timeout=3):
    with urllib.request.urlopen(url,timeout=timeout)as response:return json.load(response)


def post_json(url,value,timeout=3):
    request=urllib.request.Request(url,data=json.dumps(value,allow_nan=False).encode(),
                                   headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout)as response:return json.load(response)


def verify_service_source(context,repo_root):
    """Refuse a service loaded before the mounted inference code was updated."""
    root=Path(repo_root).resolve()
    files=context.get('implementation_sha256')
    if not files:raise ValueError('GPU service has no inference-source fingerprint')
    for relative,digest in files.items():
        path=(root/relative).resolve();path.relative_to(root)
        if not path.is_file()or sha256_file(path)!=digest:
            raise ValueError('GPU inference code changed after startup; restart data-flywheel-inference before launching the observer')


def render_hud(source,response,status,image_mode='paired_prediction'):
    """Live RGB or a paired overlay, never an old mask painted on a newer frame."""
    if image_mode not in ['live_rgb','paired_prediction']:raise ValueError('unknown debug image mode')
    if status.get('scene_monitor_sha256') or (response and 'scene_review' in response):
        from .scene_monitor_hud import render_scene_hud
        return render_scene_hud(source, response, status, image_mode)
    canvas=np.full((720,1280,3),(27,23,18),np.uint8)
    mask=None
    palette=np.array([[0,0,0],[255,245,225],[0,210,255],[70,80,255]],np.uint8)
    if source is not None:
        image=cv2.imdecode(np.frombuffer(source['data'],np.uint8),cv2.IMREAD_COLOR)
        if image is not None:
            image=cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
            if response is not None:
                mask=cv2.imdecode(np.frombuffer(base64.b64decode(response['marking_class_mask_png']),np.uint8),cv2.IMREAD_GRAYSCALE)
                if mask is not None and mask.shape==(360,640):
                    if image_mode=='paired_prediction':
                        enlarged=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST)
                        used=enlarged>0;image[used]=(.55*image[used]+.45*palette[enlarged[used]]).astype(np.uint8)
            canvas[65:605,:960]=image
    def text(value,x,y,size=.6,color=(230,230,230),thickness=1):
        cv2.putText(canvas,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)
    age=status.get('source_age_seconds')
    stale=age is None or age>2
    purposes=status.get('recording_purposes',[])
    if status.get('recording_blocked_reason'):
        label='RECORDING BLOCKED';color=(20,80,255)
    elif status['recording']:
        audit=all(p=='GT_label_acquisition_not_failure'for p in purposes)
        label='RECORDING: GT AUDIT'if audit else('RECORDING: REVIEW EPISODE'if status.get('predicted_failure_episode_active')else'RECORDING: POST-EVENT CONTEXT')
        color=(30,180,255)if audit else(50,70,255)
    elif status.get('predicted_failure_episode_active'):
        label='REVIEW REQUEST / WAITING TO RECORD';color=(50,70,255)
    elif stale:label='WAITING / STALE INPUT';color=(120,160,180)
    else:label='MONITORING / RGB IN RAM';color=(120,220,120)
    cv2.rectangle(canvas,(0,0),(1279,55),(42,36,29),-1)
    text('GP PERCEPTION QUALITY MONITOR',18,35,.82,(240,240,240),2)
    caption='%s | GP Q%s / E%s'%(status.get('perception_release','research'),status.get('quality_columns','?'),status.get('review_columns','?'))
    width=cv2.getTextSize(caption,cv2.FONT_HERSHEY_SIMPLEX,.5,1)[0][0]
    text(caption,max(510,1260-width),34,.5,(170,190,200))
    text(label,18,640,.8,color,2)
    text('This observer sends no vehicle commands. No GT is read online.',18,678,.55)
    if image_mode=='live_rgb':
        text('Live RGB; GP values and small mask use the last scored frame.',18,704,.48,(170,180,190))
        if mask is not None and mask.shape==(360,640):
            small=cv2.resize(palette[mask],(300,169),interpolation=cv2.INTER_NEAREST)
            canvas[426:595,650:950]=small
            cv2.rectangle(canvas,(650,402),(949,425),(27,23,18),-1)
            text('Last model mask / not GT',658,419,.45,(225,230,235))
    else:text('Paired prediction overlay / not GT. Image updates at inference rate.',18,704,.48,(170,180,190))
    x=977;y=90
    text('WHOLE-IMAGE LANE IoU',x,y,.53);y+=40
    if response is None:
        text('Waiting for GP...',x,y,.55)
    else:
        p=response['prediction'];a=response['acquisition']
        text('EST. '+format(p['estimated_iou'],'.3f'),x,y,.98,(140,150,160)if stale else(255,220,90),2);y+=33
        text('90%% interval [%.3f, %.3f]'%(p['interval90_lower'],p['interval90_upper']),x,y,.47);y+=25
        text('GP predictive SD %.3f'%p['quality_predictive_scale'],x,y,.48);y+=34
        contextual=p.get('contextual_review_enabled',False)
        conditional_iou=p.get('conditional_iou_enabled',False)
        text(('REVIEW ratio 'if contextual else'REVIEW score ')+format(p['review_score'],'.3f'),x,y,.55);y+=25
        if conditional_iou:
            reference=('linear'if p.get('IoU_reference_kind')=='linear_reference'else
                '%s %s'%(p.get('IoU_reference_grouping','group'),p.get('IoU_reference_group','?')))
            text('IoU reference %.3f [%s]'%(p['effective_predicted_IoU_cutoff'],
                reference if p['IoU_reference_used']else'common'),x,y,.44);y+=23
            if p.get('GP_corroboration_required'):
                text('Qlow %s | evidence %s | hard %s'%(p['quality_below_cutoff'],p['GP_corroboration_request'],p['GP_guard_request']),x,y,.4);y+=23
            else:
                text('IoU %s | GP guard %s'%(p['quality_gate_request'],p['GP_guard_request']),x,y,.43);y+=23
            if p.get('GP_guard_kind')=='separate_near_offroad':
                text('Near cut %.2f / off %.2f'%(p['GP_near_guard_cutoff'],p['GP_offroad_guard_cutoff']),x,y,.43);y+=27
            else:
                text('Entry %.2f | empirical reference'%status['recording_entry_score'],x,y,.43);y+=27
        elif contextual:
            text('Utility %.3f / local cut %.3f'%(p['utility_raw_mean'],p['contextual_entry_raw']),x,y,.43);y+=23
            if p.get('contextual_near_override'):
                text('Common near cut %.3f'%p['contextual_near_cutoff'],x,y,.43);y+=23
            text('Entry %.2f | reference %s'%(status['recording_entry_score'],
                'context'if p['contextual_reference_used']else'global'),x,y,.44);y+=27
        else:
            text('Review gate %.3f'%status['recording_entry_score'],x,y,.48);y+=28
        text('GP components (diagnostic)'if p.get('GP_guard_kind')=='none'else'Raw GP review components',x,y,.47);y+=23
        weights=status.get('review_utility_weights')or[1.,.25,.5]
        far_title='Far (diagnostic)'if weights[1]==0 or p.get('GP_guard_kind')=='separate_near_offroad'else'Far'
        for title,value in zip(['Near',far_title,'Off-road FP'],p.get('raw_error_task_mean',p['error_task_scores'])):
            text('%s  %.3f'%(title,value),x,y,.48);y+=23
        y+=8;text('GT EXPLORATION [%s]'%('ON'if status.get('GT_audit_recording_enabled')else'OFF'),x,y,.48,(40,190,255));y+=24
        text('Information %.3f nats'%a['information_gain_nats'],x,y,.46);y+=23
        text('Pending GT anchors %d'%a['pending_audit_labels'],x,y,.46);y+=29
        text('Inferred RGB context',x,y,.48);y+=23
        if p.get('environment_kind')=='compact-RGB-appearance-1':
            text('%s / group %s'%(p['environment_appearance'],p['environment_cluster']),x,y,.43);y+=23
            text('RGB appearance | OOD %s'%p['environment_ood'],x,y,.43);y+=27
        else:
            weather=['sunny','cloudy','foggy','storm','rainy','snowy'][p['predicted_weather']]
            text('%s / cluster %s'%(weather,p['environment_cluster']),x,y,.46);y+=23
            lighting=['day','twilight','night'][p['predicted_lighting']]
            text('%s | OOD %s'%(lighting,p['environment_ood']),x,y,.46);y+=27
        text('Scored RGB age %.2f s'%max(0,age or 0),x,y,.43)
        latency=status.get('source_to_prediction_latency_seconds',{}).get('p95')
        if latency is not None:text('%.2f Hz | RX->GP P95 %.2f s'%(status.get('realized_inference_hz',0),latency),x,615,.42)
    text('Clips %d | Review %d | GT audit %d'%(status['episodes'],status['failure_review_requests'],status['GT_audit_requests']),978,642,.42)
    text('Idle RGB saved: 0',978,674,.51,(120,220,120))
    text('GT pending; no auto admission',978,702,.4,(180,190,200))
    if status.get('last_error'):
        text('SERVICE: '+str(status['last_error']),18,613,.45,(40,100,255))
    ok,jpeg=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:raise RuntimeError('debug HUD encode failed')
    return jpeg.tobytes()


def main():
    import rospy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    rospy.init_node('ml_quality_monitor')
    cv2.setNumThreads(1)
    server=rospy.get_param('~server_url','http://data-flywheel-inference:8081').rstrip('/')
    timeout=float(rospy.get_param('~service_timeout',2.))
    hz=float(rospy.get_param('~inference_hz',2.))
    seconds=float(rospy.get_param('~maximum_seconds',14400.))
    image_mode=rospy.get_param('~debug_image_mode','live_rgb')
    if image_mode not in ['live_rgb','paired_prediction']:raise ValueError('unknown debug image mode')
    if not 0<hz<=10 or not 0<timeout<=5 or not 0<seconds<=43200:raise ValueError('bounded live inference settings required')
    started=time.monotonic();health=None
    while not rospy.is_shutdown()and time.monotonic()-started<120:
        try:health=get_json(server+'/health',3);break
        except Exception:rospy.logwarn_throttle(10,'Waiting for the GP GPU service');time.sleep(1)
    if health is None or not health.get('ready'):raise RuntimeError('GP service did not become ready')
    context=health['context']
    if context['uses_ground_truth']or context['emits_vehicle_commands']:raise ValueError('GT-free observer service required')
    manifest=Path(rospy.get_param('~runtime_manifest','/workspace/models/online/current.json'))
    root=Path(__file__).resolve().parents[2]
    verify_service_source(context,root)
    runtime=json.loads(manifest.read_text())
    gate_override=rospy.get_param('~recording_policy','')
    audit_override=rospy.get_param('~exploration_policy','')
    if bool(gate_override)!=bool(audit_override):raise ValueError('research overrides must specify both event policies')
    if not gate_override:
        from .event_runtime import event_runtime
        runtime,paths=event_runtime(manifest,root)
        if(context['perception_identity']!=runtime['perception_identity']or
                context['bundle_manifest_sha256']!=runtime['bundle_manifest_sha256']):
            raise ValueError('GPU service differs from the pinned launch runtime')
        gate_path=paths['event_policy'];audit_path=paths['exploration_policy']
    else:
        gate_path=Path(gate_override);audit_path=Path(audit_override)
    gate=json.loads(gate_path.read_text());audit=json.loads(audit_path.read_text())
    review_policy=context['review_policy']
    output_root=Path(rospy.get_param('~output_root','/sessions/events'))
    sid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
    output=output_root/sid
    core=EventOnlyMonitor(output,context,gate,audit,review_policy,
        enable_gt_audit=rospy.get_param('~enable_gt_audit',False),
        minimum_free_bytes=int(rospy.get_param('~minimum_free_bytes',20*1024**3)),
        maximum_bytes=int(rospy.get_param('~maximum_event_bytes',2*1024**3)))
    atomic_json(output/'observer_configuration.json',dict(debug_image_mode=image_mode,
        target_image_refresh_hz=10,target_inference_hz=hz,
        live_RGB_and_prediction_mask_are_separate=image_mode=='live_rgb',
        changes_vehicle_control=False))
    atomic_json(output_root/'active.json',dict(session=str(output),schema='event-only-active-1'))
    topic=rospy.get_param('~image_topic','/image_jpeg/compressed')
    frame_id=rospy.get_param('~frame_id','Camera-1')
    frame_lock=threading.Lock();latest=[None];stop=threading.Event();web_frame=[None]
    def callback(message):
        with core.lock:core.received_callbacks+=1
        if(message.header.frame_id!=frame_id or not('jpeg'in message.format.lower()or'jpg'in message.format.lower())):return
        data=bytes(message.data)
        try:
            if len(data)>2*1024**2 or jpeg_size(data)!=(1280,720):return
        except ValueError:return
        metadata=dict(received_utc=utc(),ros_header_seq=int(message.header.seq),ros_frame_id=message.header.frame_id,
                      ros_stamp_seconds=int(message.header.stamp.secs),ros_stamp_nanoseconds=int(message.header.stamp.nsecs))
        with frame_lock:
            if latest[0]is not None:core.latest_slot_overwrites+=1
            latest[0]=(data,metadata,time.monotonic()-core.started)
    subscriber=rospy.Subscriber(topic,CompressedImage,callback,queue_size=1,buff_size=16*1024**2)
    status_publisher=rospy.Publisher('/ml_quality/status',String,queue_size=1)
    image_publisher=rospy.Publisher('/ml_quality/debug/compressed',CompressedImage,queue_size=1)
    def inference():
        last_id=None
        while not stop.is_set():
            tick=time.monotonic();source=core.latest_frame()
            if source and source['source_id']!=last_id:
                last_id=source['source_id']
                request=urllib.request.Request(server+'/score',data=source['data'],
                    headers={'Content-Type':'image/jpeg','X-Source-Id':source['source_id'],'X-Session-Id':sid})
                try:
                    with urllib.request.urlopen(request,timeout=timeout)as result:response=json.load(result)
                    if stop.is_set():break
                    event=core.accept(response,source)
                    core.last_error=None
                except Exception as exc:
                    core.last_error=type(exc).__name__
                    rospy.logwarn_throttle(5,'GP inference/result unavailable: '+type(exc).__name__)
            for _ in range(2):
                pending=core.next_label_commit()
                if pending is None or stop.is_set():break
                try:
                    receipt=post_json(server+'/commit-label',dict(source_id=pending['source_id'],session_id=sid,recording_accepted=True),timeout)
                    core.label_commit_finished(pending['source_id'],receipt)
                except HTTPError as exc:
                    if exc.code==400:
                        core.label_commit_finished(pending['source_id'],dict(http_status=400,reason='source expired or rejected'),failed=True)
                    else:core.last_error='acquisition_commit_pending';break
                except Exception:
                    core.last_error='acquisition_commit_pending';break
            stop.wait(max(0,1/hz-(time.monotonic()-tick)))
    worker=threading.Thread(target=inference,daemon=True);worker.start()
    class WebHandler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path=='/':
                html=b'''<!doctype html><meta charset="utf-8"><title>GP quality monitor</title>
<style>body{margin:0;background:#12171e;color:white;font-family:sans-serif}img{width:100%;height:100vh;object-fit:contain}</style>
<img src="/stream.mjpg" alt="Live estimated IoU and event-only recording status">'''
                self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(html)));self.end_headers();self.wfile.write(html)
            elif self.path=='/state':
                data=json.dumps(core.status(),allow_nan=False).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            elif self.path=='/stream.mjpg':
                self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.end_headers()
                try:
                    while not stop.is_set():
                        jpeg=web_frame[0]
                        if jpeg:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                        stop.wait(.1)
                except (BrokenPipeError,ConnectionResetError):pass
            else:self.send_error(404)
    web=ThreadingHTTPServer(('0.0.0.0',int(rospy.get_param('~web_port',8765))),WebHandler)
    web.daemon_threads=True
    threading.Thread(target=web.serve_forever,daemon=True).start()
    rospy.loginfo('Event-only GP observer ready. Output: %s; debug monitor port8765',output)
    last_status=-1.;last_render=-1.
    try:
        while not rospy.is_shutdown()and time.monotonic()-started<seconds:
            with frame_lock:item=latest[0];latest[0]=None
            if item:core.observe(item[0],item[1],item[2])
            core.tick();now=time.monotonic();status=core.status()
            if now-last_status>=1:
                atomic_json(output/'status.json',status);status_publisher.publish(String(data=json.dumps(status,allow_nan=False)));last_status=now
            if now-last_render>=.1:
                with core.lock:
                    status=core.status()
                    response=core.last_prediction
                    source=core.latest_frame()if image_mode=='live_rgb'else core.prediction_source or core.latest_frame()
                jpeg=render_hud(source,response,status,image_mode);web_frame[0]=jpeg
                message=CompressedImage();message.header.stamp=rospy.Time.now();message.header.frame_id='ml_quality_debug';message.format='jpeg';message.data=jpeg;image_publisher.publish(message);last_render=now
            stop.wait(.01)
    finally:
        stop.set();subscriber.unregister();worker.join(timeout=3*timeout+2);web.shutdown();web.server_close();core.close()
        rospy.loginfo('GP observer stopped; idle RGB files saved=0, event clips=%d',core.recorder.episodes)


if __name__=='__main__':main()

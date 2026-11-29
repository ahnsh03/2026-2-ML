"""Record the browser HUD for an explicit presentation demo, with timing QA.

This intentionally records the displayed HUD, including monitoring periods.
It does not enable idle raw-RGB logging in the online dataset collector.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,signal,subprocess,time,urllib.request
import cv2,numpy as np


def utc():return datetime.now(timezone.utc).isoformat()
def state(url):
    with urllib.request.urlopen(url,timeout=3)as r:return json.load(r)


def inspect_video(path):
    capture=cv2.VideoCapture(str(path))
    if not capture.isOpened():raise ValueError('recorded video cannot be decoded')
    fps=capture.get(cv2.CAP_PROP_FPS);previous=None;frames=0;changed=0;differences=[];geometry=None
    while True:
        ok,frame=capture.read()
        if not ok:break
        if geometry is None:geometry=list(frame.shape[:2])
        if list(frame.shape[:2])!=[720,1280]:raise ValueError('HUD video dimensions changed')
        # Exclude numeric text and the separate older-inference mask inset.
        crop=frame[65:605,:640]
        if previous is not None:
            d=float(np.abs(crop.astype(np.int16)-previous).mean());differences.append(d)
            changed+=int(d>.02)
        previous=crop.astype(np.int16);frames+=1
    capture.release()
    if frames<2 or not 1<=fps<=15:raise ValueError('insufficient or invalid video frames')
    return dict(frames=frames,fps=fps,hw=geometry,encoded_duration_seconds=frames/fps,
        main_RGB_changed_frame_fraction=changed/(frames-1),
        main_RGB_mean_absolute_frame_delta=float(np.mean(differences)),
        scope='Display-refresh diagnostic only. Motion/standstills are measured independently from actual vehicle telemetry.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ffmpeg',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--url',default='http://127.0.0.1:8765');p.add_argument('--seconds',type=float,required=True)
    p.add_argument('--fps',type=int,default=8);a=p.parse_args()
    if not 5<=a.seconds<=900 or not 1<=a.fps<=15:raise ValueError('bounded demo duration and fps required')
    output=a.output.resolve();temporary=output.with_name(output.stem+'.partial.mp4')
    receipt=output.with_suffix('.json');states=output.with_suffix('.states.jsonl');log=output.with_suffix('.ffmpeg.log')
    if any(path.exists()for path in [output,temporary,receipt,states,log]):raise ValueError('preserve an existing recording')
    first=state(a.url.rstrip('/')+'/state')
    if first['emits_vehicle_commands']or first['uses_ground_truth']or first['idle_RGB_files_written']!=0:raise ValueError('expected GT-free event-only observer')
    output.parent.mkdir(parents=True,exist_ok=True);started=utc();begin=time.monotonic();error=None;rows=0;last=first
    command=[str(a.ffmpeg),'-hide_banner','-loglevel','warning','-n',
        '-use_wallclock_as_timestamps','1','-f','mpjpeg','-i',a.url.rstrip('/')+'/stream.mjpg',
        '-an','-vf','setpts=PTS-STARTPTS,fps='+str(a.fps),'-c:v','libx264','-preset','veryfast',
        '-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    with log.open('x')as logs,states.open('x')as series:
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=logs,stderr=subprocess.STDOUT)
        try:
            while time.monotonic()-begin<a.seconds:
                if process.poll()is not None:raise RuntimeError('video encoder ended before the bounded demo')
                last=state(a.url.rstrip('/')+'/state')
                if last.get('perception_release')!=first.get('perception_release'):raise ValueError('do not mix perception versions in one presentation recording')
                series.write(json.dumps(dict(utc=utc(),recorder_elapsed_seconds=time.monotonic()-begin,monitor=last),allow_nan=False)+'\n');series.flush();rows+=1
                time.sleep(.5)
        except (KeyboardInterrupt,SystemExit):pass
        except BaseException as exc:error=repr(exc);raise
        finally:
            if process.poll()is None:process.send_signal(signal.SIGINT)
            try:code=process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();code=process.wait();error=error or'encoder termination timeout'
    ended=utc();elapsed=time.monotonic()-begin
    if error is not None or code not in [0,255]:raise RuntimeError('preserve partial recording and encoder log; '+str(error or code))
    qa=inspect_video(temporary)
    if abs(qa['encoded_duration_seconds']/elapsed-1)>.1:raise ValueError('video duration differs from real elapsed time; preserve partial evidence')
    temporary.rename(output)
    receipt.write_text(json.dumps(dict(version='actual-HUD-demo-video-1',process_started_utc=started,
        encoder_stopped_utc=ended,recorder_wall_seconds=elapsed,initial_status=first,final_status=last,
        ffmpeg_version=subprocess.check_output([str(a.ffmpeg),'-version'],text=True,timeout=10).splitlines()[0],
        ffmpeg_binary_sha256=hashlib.sha256(a.ffmpeg.read_bytes()).hexdigest(),encoder_returncode=code,
        status_samples=rows,video=output.name,video_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        state_series_sha256=hashlib.sha256(states.read_bytes()).hexdigest(),QA=qa,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        intentional_presentation_video=True,idle_raw_RGB_dataset_logging_enabled=False,
        scope='Wall-clock timestamped browser HUD recording. GP estimates are not GT. Separate vehicle telemetry proves actual driving, and event clips remain the GT-pending dataset.'),indent=2,allow_nan=False)+'\n')
    print('RECORDED HUD',output.name,qa,flush=True)


if __name__=='__main__':main()

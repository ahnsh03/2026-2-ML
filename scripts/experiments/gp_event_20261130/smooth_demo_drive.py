"""Continuous research-only drive; never part of the manual-wheel ROS launch.

One placement, one uninterrupted route and a soft terminal stop replace short
stop/place cycles. The independent Windows relay retains its stale watchdog.
"""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse,json,math,sys,time
import numpy as np

repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo))
from scripts.experiments.roi9_drive_20261126.collect import (
    Session,message,norm,save,digest,utc,Empty,GEAR_MODE_P,GEAR_MODE_D,
    VEHICLE_CONTROL_KEYBOARD,VEHICLE_CONTROL_AUTO_MODE)
from simulator_control.smooth_tracking import SmoothTracker


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['plan','output','udp-relay']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--endpoint',default='host.docker.internal:7789')
    p.add_argument('--target-kph',type=float,default=SmoothTracker.cruise_kph)
    p.add_argument('--native-velocity-divisor',type=float,default=3.6)
    p.add_argument('--steering-range-deg',type=float,default=40.)
    p.add_argument('--condition-settle-seconds',type=float,default=4.)
    p.add_argument('--maximum-seconds',type=float,default=900.)
    p.add_argument('--hard-stop-utc',required=True)
    a=p.parse_args();deadline=datetime.fromisoformat(a.hard_stop_utc)
    if deadline.tzinfo is None or not 0<a.target_kph<=SmoothTracker.cruise_kph or not 0<a.maximum_seconds<=900:
        raise ValueError('timezone-aware deadline and bounded low-speed drive required')
    if a.output.exists():raise ValueError('preserve previous drive evidence')
    plan=json.loads(a.plan.read_text());points=np.asarray(plan['points'],float)
    tracker=SmoothTracker(points,target_kph=a.target_kph,steering_range_deg=a.steering_range_deg)
    if not 30<tracker.stations[-1]<=1500:raise ValueError('bounded continuous route required')
    a.output.mkdir(parents=True);session=Session(a)
    state=session.state();mode=session.actor.GetVehicleControlMode(session.ego,timeout=5)
    command_path=a.udp_relay/'command.json'
    armed=command_path.exists() and json.loads(command_path.read_text())['armed']
    if(state.vehicle_state.gear_mode!=GEAR_MODE_P or norm(state.global_velocity)/a.native_velocity_divisor>.02
       or armed or mode.mode not in [VEHICLE_CONTROL_KEYBOARD,VEHICLE_CONTROL_AUTO_MODE]):
        session.channel.close();raise ValueError('fresh disarmed relay, Park and standstill required')
    initial=dict(utc=utc(),ego=message(state),mode=message(mode),weather=message(session.environment.GetWeather(Empty(),timeout=5)),
        weather_type=session.environment.GetWeather(Empty(),timeout=5).type,
        time=message(session.environment.GetTime(Empty(),timeout=5)))
    save(a.output/'before.json',initial)
    save(a.output/'design.json',dict(version=SmoothTracker.profile,plan_sha256=digest(a.plan),
        driver_sha256=digest(Path(__file__)),controller_sha256=digest(repo/'src/simulator_control/smooth_tracking.py'),
        target_kph=a.target_kph,route_length_m=float(tracker.stations[-1]),
        uses_ground_truth=False,requests_sensor_capture=False,driver_emits_vehicle_commands=True,
        observer_emits_vehicle_commands=False,steering='LEFT-positive interface;26R1 wire inversion occurs only in relay',
        scope='Operational smooth-driving demonstration. No accuracy claim from recording frequency.'))
    stream=(a.output/'control.jsonl').open('x',buffering=64*1024)
    phases=(a.output/'phases.jsonl').open('x',buffering=1)
    phase=lambda name,**values:phases.write(json.dumps(dict(utc=utc(),phase=name,**values),allow_nan=False)+'\n')
    pool=ThreadPoolExecutor(max_workers=1);future=None;records=[];completed=False;error=None;restore=None
    schedule=sorted(plan.get('conditions',[dict(station_m=0.,weather=0,hour=13)]),key=lambda r:r['station_m'])
    condition_index=0;steady=False
    try:
        first=schedule[0];receipt=session.set_condition(first['weather'],first['hour'])
        save(a.output/'initial_condition.json',receipt);condition_index=1
        session.place(plan['start_pose'])
        phase('initial_placement_complete',weather=first['weather'],hour=first['hour'])
        session.mode(VEHICLE_CONTROL_AUTO_MODE);session.gear(GEAR_MODE_D)
        for _ in range(4):session.control(throttle=0,brake=0,steer=0);time.sleep(.05)
        began=time.monotonic();previous=began-.05;last_flush=began
        progress_time=began;progress_station=0.
        phase('continuous_drive_begin')
        while True:
            tick=time.monotonic()
            if(datetime.now(timezone.utc)>=deadline or(a.output/'STOP').exists()
                    or tick-began>a.maximum_seconds):raise InterruptedError('bounded drive deadline/stop')
            state=session.state();speed=norm(state.global_velocity)/a.native_velocity_divisor
            xy=np.array([state.transform.location.x,state.transform.location.y])
            dt=tick-previous;previous=tick
            result=tracker.update(xy,state.transform.rotation.z,speed,dt)
            if result['cte_m']>1. or speed>max(3.2,a.target_kph/3.6+.8):raise RuntimeError('tracking or speed guard exceeded')
            if tick-began>15 and result['station_m']<2:raise RuntimeError('no measured progress')
            if result['station_m']-progress_station>=.5:
                progress_time=tick;progress_station=result['station_m']
            if steady and tick-progress_time>5 and result['remaining_m']>5:
                raise RuntimeError('continuous-drive progress stalled; stop rather than push an obstacle')
            if result['remaining_m']<2 and speed<.15:completed=True;break
            if result['station_m']>15 and not steady:
                steady=True;phase('steady_drive_begin',station_m=result['station_m'])
            if future is not None and future.done():
                phase('condition_ready',condition=schedule[condition_index-1],receipt=future.result())
                future=None
            if(future is None and condition_index<len(schedule)
                    and result['station_m']>=schedule[condition_index]['station_m']):
                condition=schedule[condition_index];condition_index+=1
                phase('condition_change_begin',condition=condition)
                future=pool.submit(session.set_condition,condition['weather'],condition['hour'])
            session.control(throttle=result['throttle'],brake=result['brake'],steer=result['steer'])
            row=dict(utc=utc(),elapsed=tick-began,xy=xy.tolist(),yaw_deg=state.transform.rotation.z,
                actual_steering_deg=session.last_udp_state['front_steer_deg'],**result)
            records.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n')
            if tick-last_flush>=1:stream.flush();last_flush=tick
            time.sleep(max(0,.05-(time.monotonic()-tick)))
        phase('continuous_drive_end')
        session.control();session.hold()
    except BaseException as exc:error=repr(exc);raise
    finally:
        try:session.control()
        except BaseException:pass
        if future is not None:
            try:future.result(timeout=20)
            except BaseException as exc:
                if error is None:error='weather task: '+repr(exc)
        pool.shutdown(wait=True);phase('restoration_begin')
        try:restore=session.restore(initial)
        except BaseException as exc:restore=dict(verified=False,exception=repr(exc))
        finally:session.channel.close();stream.close();phases.close()
        cruise=[r for r in records if r['station_m']>15 and r['remaining_m']>15]
        save(a.output/'completion.json',dict(completed=completed,error=error,restoration=restore,
            rows=len(records),distance_m=records[-1]['station_m']if records else 0,
            maximum_cte_m=max((r['cte_m']for r in records),default=None),
            maximum_speed_mps=max((r['speed_mps']for r in records),default=None),
            cruise_rows=len(cruise),cruise_speed_std_mps=float(np.std([r['speed_mps']for r in cruise]))if cruise else None,
            cruise_standstill_samples=sum(r['speed_mps']<.2 for r in cruise),
            driver_emits_vehicle_commands=True,observer_emits_vehicle_commands=False,
            scope='Final relay exit and Keyboard/Park re-arm are a separate verified step; UDP Park packets can leave AUTO mode.'))
        if not restore or not restore.get('verified'):raise RuntimeError('drive pose/environment restoration not verified')
    if completed:(a.output/'_SUCCESS').write_text(digest(a.output/'completion.json')+'\n')


if __name__=='__main__':main()

"""Low-speed research drive for an independently running RGB-only observer.

This helper controls the simulator. It is separate from online.sh, requests no
sensor/GT capture and must not run while a person is driving with the wheel.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import math
import time
import sys
import numpy as np

repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo))
from scripts.experiments.roi9_drive_20261126.collect import (
    Session,geometry,norm,message,save,append,digest,utc,Empty,
    GEAR_MODE_P,GEAR_MODE_D,VEHICLE_CONTROL_AUTO_MODE,VEHICLE_CONTROL_KEYBOARD)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['plan','output','udp-relay']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--route',required=True);p.add_argument('--weather',type=int,required=True);p.add_argument('--hour',type=int,required=True)
    p.add_argument('--endpoint',default='host.docker.internal:7789');p.add_argument('--target-kph',type=float,default=4.)
    p.add_argument('--steering-range-deg',type=float,default=40.);p.add_argument('--native-velocity-divisor',type=float,default=3.6)
    p.add_argument('--condition-settle-seconds',type=float,default=4.);p.add_argument('--hard-stop-utc',required=True)
    a=p.parse_args();deadline=datetime.fromisoformat(a.hard_stop_utc)
    if not 0<a.target_kph<=4 or not 0<=a.weather<=5 or not 0<=a.hour<=23 or a.condition_settle_seconds<4:
        raise ValueError('bounded speed, supported preset/hour and at least4s settling required')
    if deadline.tzinfo is None or datetime.now(timezone.utc)>=deadline:raise ValueError('future timezone-aware deadline required')
    if a.output.exists():raise ValueError('preserve an existing live-drive record')
    import json
    plan=json.loads(a.plan.read_text());route=next(v for v in plan['routes']if v['route_id']==a.route)
    points=np.asarray(route['points'],float)
    if(points.ndim!=2 or points.shape[1]<2 or len(points)<2 or not np.isfinite(points).all()
       or np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1).sum()>50):raise ValueError('a short finite route of at most50m is required')
    a.output.mkdir(parents=True);session=Session(a)
    state=session.state();mode=session.actor.GetVehicleControlMode(session.ego,timeout=5)
    if state.vehicle_state.gear_mode!=GEAR_MODE_P or norm(state.global_velocity)/a.native_velocity_divisor>.02 or mode.mode!=VEHICLE_CONTROL_KEYBOARD:
        session.channel.close();raise ValueError('research drive requires verified keyboard Park/standstill')
    weather=session.environment.GetWeather(Empty(),timeout=5)
    initial=dict(utc=utc(),ego=message(state),mode=message(mode),weather_type=weather.type,
        weather=message(weather),time=message(session.environment.GetTime(Empty(),timeout=5)))
    save(a.output/'before.json',initial)
    source=Path(__file__);(a.output/'driver_source.py').write_bytes(source.read_bytes())
    save(a.output/'design.json',dict(version='rgb-observer-research-drive-1',route=route,
        weather=a.weather,hour=a.hour,target_kph=a.target_kph,plan_sha256=digest(a.plan),source_sha256=digest(source),
        reused_control_source_sha256=digest(repo/'scripts/experiments/roi9_drive_20261126/collect.py'),
        emits_vehicle_commands=True,requests_sensor_capture=False,uses_ground_truth=False,
        scope='Post-adoption operational demonstration, not an independent accuracy test. The RGB observer runs separately and does not control the vehicle.'))
    controls=[];error=None;completed=False;restoration=None
    try:
        append(a.output/'phases.jsonl',dict(utc=utc(),phase='transition_begin',reason='condition/parked placement; exclude from steady-state interpretations'))
        receipt=session.set_condition(a.weather,a.hour);save(a.output/'condition_receipt.json',receipt)
        session.place(route['start_pose']);s=session.state();_,_,stations=geometry(points,[s.transform.location.x,s.transform.location.y])
        append(a.output/'phases.jsonl',dict(utc=utc(),phase='steady_drive_begin',weather=a.weather,hour=a.hour))
        session.mode(VEHICLE_CONTROL_AUTO_MODE);session.gear(GEAR_MODE_D)
        for _ in range(4):session.control();time.sleep(.05)
        began=time.monotonic()
        while True:
            tick=time.monotonic()
            if datetime.now(timezone.utc)>=deadline or(a.output/'STOP').exists():raise InterruptedError('live-drive deadline/stop')
            if tick-began>75:raise TimeoutError('bounded live-drive timeout')
            s=session.state();xy=np.array([s.transform.location.x,s.transform.location.y]);station,cte,_=geometry(points,xy)
            speed=norm(s.global_velocity)/a.native_velocity_divisor
            if cte>1 or speed>2.2:raise RuntimeError('tracking/speed bound exceeded')
            if stations[-1]-station<1.3:completed=True;break
            if tick-began>10 and station<1:raise RuntimeError('no measured progress')
            goal=min(station+4.,float(stations[-1]));target=np.array([np.interp(goal,stations,points[:,i])for i in [0,1]])
            yaw=math.radians(s.transform.rotation.z);bearing=math.atan2(*(target-xy)[::-1]);alpha=(bearing-yaw+math.pi)%(2*math.pi)-math.pi
            delta=math.atan2(2*2.7*math.sin(alpha),max(np.linalg.norm(target-xy),1.5))
            steer=float(np.clip(delta/math.radians(a.steering_range_deg),-.5,.5));target_speed=a.target_kph/3.6
            throttle=float(np.clip(.14+.16*(target_speed-speed),0,.3));brake=.25 if speed>target_speed+.35 else 0.
            session.control(throttle=0 if brake else throttle,brake=brake,steer=steer)
            row=dict(utc=utc(),elapsed=tick-began,station_m=station,cte_m=cte,speed_mps=speed,
                xy=xy.tolist(),command=dict(throttle=0 if brake else throttle,brake=brake,steer=steer))
            controls.append(row);append(a.output/'control.jsonl',row)
            time.sleep(max(0,.06-(time.monotonic()-tick)))
        session.control();session.hold()
        append(a.output/'phases.jsonl',dict(utc=utc(),phase='steady_drive_end'))
    except BaseException as exc:error=repr(exc);raise
    finally:
        append(a.output/'phases.jsonl',dict(utc=utc(),phase='restoration_begin'))
        restoration=session.restore(initial);session.channel.close()
        save(a.output/'completion.json',dict(completed=completed,error=error,restoration=restoration,
            control_rows=len(controls),maximum_cte_m=max((v['cte_m']for v in controls),default=None),
            maximum_speed_mps=max((v['speed_mps']for v in controls),default=None),
            measured_distance_m=max((v['station_m']for v in controls),default=0)-min((v['station_m']for v in controls),default=0),
            requested_sensor_capture=False,uses_ground_truth=False,emits_vehicle_commands=True,completed_utc=utc()))
        if not restoration.get('verified'):raise RuntimeError('live research drive restoration was not verified')
    if completed:(a.output/'_SUCCESS').write_text(digest(a.output/'completion.json')+'\n')
    print('RGB OBSERVER RESEARCH DRIVE',a.route,completed,len(controls),flush=True)


if __name__=='__main__':main()

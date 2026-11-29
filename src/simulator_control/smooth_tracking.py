"""Continuous low-speed pure pursuit and jerk-limited PI pedal control."""
import math
import numpy as np


class SmoothTracker:
    def __init__(self,points,target_kph=8.,wheelbase=2.7,steering_range_deg=40.):
        self.points=np.asarray(points,float)
        if (self.points.ndim!=2 or self.points.shape[1]<2 or len(self.points)<2
                or not np.isfinite(self.points).all()or not 0<target_kph<=10):
            raise ValueError('finite route and bounded research speed required')
        self.delta=np.diff(self.points[:,:2],axis=0)
        self.length=np.linalg.norm(self.delta,axis=1)
        if (self.length<1e-5).any():raise ValueError('remove duplicate route points')
        self.stations=np.r_[0,np.cumsum(self.length)]
        self.target_speed=target_kph/3.6;self.wheelbase=wheelbase
        self.max_steer=math.radians(steering_range_deg)
        self.station=0.;self.vref=0.;self.integral=0.;self.accel=0.;self.steer=0.
        self.previous_time=None

    def update(self,xy,yaw_deg,speed_mps,dt):
        if not .01<=dt<=.25 or not math.isfinite(speed_mps)or speed_mps<0:
            raise ValueError('bounded monotonic control interval and nonnegative speed required')
        xy=np.asarray(xy,float)
        if xy.shape!=(2,)or not np.isfinite(xy).all()or not math.isfinite(yaw_deg):
            raise ValueError('finite current vehicle pose required')
        valid=(self.stations[:-1]>=max(0,self.station-3))&(self.stations[:-1]<=self.station+12)
        indices=np.flatnonzero(valid)
        if not len(indices):raise ValueError('route progress left its bounded tracking window')
        d=self.delta[indices];base=self.points[indices,:2]
        t=np.clip(np.einsum('ij,ij->i',xy-base,d)/self.length[indices]**2,0,1)
        projections=base+t[:,None]*d;distance=np.linalg.norm(projections-xy,axis=1)
        k=int(distance.argmin());i=int(indices[k]);cte=float(distance[k])
        projected=float(self.stations[i]+t[k]*self.length[i])
        self.station=max(self.station,projected)
        remaining=max(0.,float(self.stations[-1]-self.station))
        lookahead=max(3.5,min(7.,3.5+1.1*speed_mps))
        goal=min(self.station+lookahead,float(self.stations[-1]))
        target=np.array([np.interp(goal,self.stations,self.points[:,j])for j in [0,1]])
        yaw=math.radians(yaw_deg);bearing=math.atan2(target[1]-xy[1],target[0]-xy[0])
        alpha=(bearing-yaw+math.pi)%(2*math.pi)-math.pi
        delta=math.atan2(2*self.wheelbase*math.sin(alpha),max(float(np.linalg.norm(target-xy)),1.)*.844)
        wanted=float(np.clip(delta/self.max_steer,-.65,.65))
        slew=.65/self.max_steer*dt
        self.steer=float(np.clip(wanted,self.steer-slew,self.steer+slew))
        desired_speed=min(self.target_speed,math.sqrt(2*.45*max(remaining-1.5,0.)))
        self.vref=float(np.clip(desired_speed,self.vref-.5*dt,self.vref+.45*dt))
        error=self.vref-speed_mps
        self.integral=float(np.clip(self.integral+error*dt,-.8,.8))
        desired_accel=float(np.clip(1.1*error+.25*self.integral,-.6,.6))
        self.accel=float(np.clip(desired_accel,self.accel-.55*dt,self.accel+.55*dt))
        # Monotonic simulator pedal-response reference. Closed-loop evidence
        # must still check this mapping on the current simulator release.
        throttle=float(np.interp(max(self.accel,0),[0,.22,.38,.59,.87],[0,.10,.15,.20,.30]))
        brake=float(np.interp(max(-self.accel,0),[0,.91,1.55,2.05,2.71],[0,.05,.10,.15,.20]))
        return dict(station_m=self.station,remaining_m=remaining,cte_m=cte,speed_mps=speed_mps,
            desired_speed_mps=desired_speed,ramped_speed_mps=self.vref,acceleration_command_mps2=self.accel,
            throttle=throttle,brake=brake,steer=self.steer,lookahead_m=lookahead,
            heading_to_target_rad=alpha)

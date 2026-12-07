"""MGeo path following for forward MORAI collection drives.

Steering is normalized and left-positive. Only the 26.R1 UDP relay changes sign.
The Expert controller in INHA-AIM/AIMDrive informed the speed-dependent pursuit
and longitudinal PID with derivative on measurement and conditional integration.
"""
import math

import numpy as np


class SmoothTracker:
    cruise_kph = 20.
    profile = 'aimdrive-expert-udp-v1'

    def __init__(self, points, target_kph=cruise_kph, wheelbase=3., steering_range_deg=40.):
        self.points = np.asarray(points, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] < 2 or len(self.points) < 2
                or not np.isfinite(self.points).all() or not 0 < target_kph <= self.cruise_kph
                or not math.isfinite(wheelbase) or wheelbase <= 0 or not 0 < steering_range_deg < 90):
            raise ValueError('finite route, vehicle geometry and bounded cruise speed required')
        self.delta = np.diff(self.points[:, :2], axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        if (self.length < 1e-5).any():
            raise ValueError('remove duplicate route points')
        self.stations = np.r_[0., np.cumsum(self.length)]
        self.target_speed = target_kph / 3.6
        self.wheelbase = wheelbase
        self.max_steer = math.radians(steering_range_deg)
        self.station = self.vref = self.integral = self.accel = self.steer = 0.
        self.previous_speed = None
        self.measured_acceleration = 0.

        # Sample curvature in metres so MGeo point spacing does not set the gain.
        self.profile_stations = np.linspace(0., self.stations[-1], max(2, math.ceil(self.stations[-1]) + 1))
        before = self._point(self.profile_stations - 2.5)
        centre = self._point(self.profile_stations)
        after = self._point(self.profile_stations + 2.5)
        incoming, outgoing = centre - before, after - centre
        twice_area = np.abs(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0])
        sides = (np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
                 * np.linalg.norm(after - before, axis=1))
        curvature = np.divide(2 * twice_area, sides, out=np.zeros_like(sides), where=sides > 1e-8)
        self.speed_limits = np.minimum(self.target_speed, np.sqrt(1.1 / np.maximum(curvature, 1e-6)))
        for i in range(len(self.speed_limits) - 2, -1, -1):
            ds = self.profile_stations[i + 1] - self.profile_stations[i]
            self.speed_limits[i] = min(self.speed_limits[i], math.sqrt(self.speed_limits[i + 1]**2 + 2 * .5 * ds))

    def _point(self, station):
        return np.stack([np.interp(station, self.stations, self.points[:, j]) for j in (0, 1)], axis=-1)

    def update(self, xy, yaw_deg, speed_mps, dt):
        if not .01 <= dt <= .25 or not math.isfinite(speed_mps) or speed_mps < 0:
            raise ValueError('bounded monotonic control interval and nonnegative speed required')
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not math.isfinite(yaw_deg):
            raise ValueError('finite current vehicle pose required')

        # Bound progress on a self-crossing route and include long overlapping segments.
        lo = max(0, self.stations.searchsorted(self.station - 3., side='right') - 1)
        hi = min(len(self.delta), self.stations.searchsorted(self.station + 12., side='right'))
        delta = self.delta[lo:hi]
        offsets = xy - self.points[lo:hi, :2]
        fractions = np.clip(np.einsum('ij,ij->i', offsets, delta) / self.length[lo:hi]**2, 0., 1.)
        distances = np.linalg.norm(offsets - fractions[:, None] * delta, axis=1)
        nearest = int(np.argmin(distances))
        segment = lo + nearest
        self.station = max(self.station, float(self.stations[segment] + fractions[nearest] * self.length[segment]))
        remaining = self.stations[-1] - self.station

        lookahead = float(np.clip(3.8 + .85 * speed_mps, 3.8, 8.))
        target = self._point(self.station + lookahead)
        if remaining < lookahead:
            # Retain a steering preview while slowing at the end of a finite capture segment.
            target += (lookahead - remaining) * self.delta[-1] / self.length[-1]
        offset = target - xy
        bearing = math.atan2(offset[1], offset[0]) - math.radians(yaw_deg)
        angle = math.atan2(math.sin(bearing), math.cos(bearing))
        distance = max(float(np.linalg.norm(offset)), 1.)
        wheel_angle = math.atan2(2 * self.wheelbase * math.sin(angle), distance)
        wanted = float(np.clip(wheel_angle / self.max_steer, -.65, .65))
        filtered_step = -math.expm1(-dt / .22) * (wanted - self.steer)
        step_limit = math.radians(18.) * dt / self.max_steer
        self.steer += float(np.clip(filtered_step, -step_limit, step_limit))

        curve_speed = float(np.interp(self.station, self.profile_stations, self.speed_limits))
        desired_speed = min(curve_speed, math.sqrt(2 * .45 * max(remaining - 1.5, 0.)))
        self.vref += float(np.clip(desired_speed - self.vref, -.5 * dt, .45 * dt))
        error = self.vref - speed_mps
        if self.previous_speed is not None:
            measured = (speed_mps - self.previous_speed) / dt
            self.measured_acceleration += -math.expm1(-dt / .35) * (measured - self.measured_acceleration)
        self.previous_speed = speed_mps
        candidate = float(np.clip(self.integral + error * dt, -1.5, 1.5))
        feedback = 1.1 * error - .18 * self.measured_acceleration
        requested = feedback + .27 * candidate
        if abs(requested) <= .65 or requested * error <= 0:
            self.integral = candidate
        requested = float(np.clip(feedback + .27 * self.integral, -.65, .65))
        self.accel += float(np.clip(requested - self.accel, -.55 * dt, .55 * dt))
        throttle = float(np.interp(max(self.accel, 0.), [0, .22, .38, .59, .87], [0, .10, .15, .20, .30]))
        brake = float(np.interp(max(-self.accel, 0.), [0, .91, 1.55, 2.05, 2.71], [0, .05, .10, .15, .20]))
        return dict(station_m=self.station, remaining_m=remaining, cte_m=float(distances[nearest]),
                    speed_mps=speed_mps, desired_speed_mps=desired_speed, ramped_speed_mps=self.vref,
                    acceleration_command_mps2=self.accel, throttle=throttle, brake=brake, steer=self.steer,
                    lookahead_m=lookahead, heading_to_target_rad=angle)

import unittest
import numpy as np
from simulator_control.smooth_tracking import SmoothTracker


class SmoothTrackingTest(unittest.TestCase):
    def test_shared_cruise_target_on_a_long_straight(self):
        points = [[0, 0], [200, 0]]
        command = SmoothTracker(points).update([1., 0.], 0., 0., .05)
        self.assertAlmostEqual(command['desired_speed_mps'] * 3.6, 20.)
        with self.assertRaises(ValueError):
            SmoothTracker(points, target_kph=21.)

    def test_command_jerk_and_steering_slew_are_bounded(self):
        tracker=SmoothTracker([[0,0],[10,0],[20,10],[30,10]])
        old_accel=0.;old_steer=0.
        for speed in [0.,0.,3.,3.,0.,0.]:
            command=tracker.update([1.,.2],0,speed,.05)
            self.assertLessEqual(abs(command['acceleration_command_mps2']-old_accel),.55*.05+1e-12)
            self.assertLessEqual(abs(command['steer']-old_steer),.65/tracker.max_steer*.05+1e-12)
            self.assertEqual(command['throttle']*command['brake'],0)
            old_accel=command['acceleration_command_mps2'];old_steer=command['steer']

    def test_crossing_geometry_does_not_jump_to_a_later_route_visit(self):
        tracker=SmoothTracker([[0,0],[10,0],[10,10],[0,10],[0,0],[10,0]])
        command=tracker.update([2.,.1],0,.5,.05)
        self.assertAlmostEqual(command['station_m'],2.)
        self.assertAlmostEqual(command['cte_m'],.1)

    def test_end_of_route_ramps_reference_to_zero(self):
        tracker=SmoothTracker([[0,0],[5,0],[10,0]])
        command=tracker.update([9.,0],0,0,.05)
        self.assertEqual(command['desired_speed_mps'],0.)

    def test_profile_brakes_before_an_upcoming_tight_curve(self):
        theta = np.linspace(0, np.pi / 2, 13)[1:]
        bend = np.column_stack((20 + 4*np.sin(theta), 4*(1 - np.cos(theta))))
        points = np.vstack(([[0, 0], [10, 0], [20, 0]], bend, [[24, 20]]))
        tracker = SmoothTracker(points, target_kph=12)
        first = tracker.update([1., 0.], 0., 1., .05)
        tracker.update([10., 0.], 0., 2., .05)
        preview = tracker.update([18., 0.], 0., 2., .05)
        self.assertLess(preview['desired_speed_mps'], first['desired_speed_mps'])
        self.assertGreater(preview['steer'], 0.)

    def test_steering_at_a_short_endpoint_keeps_a_full_preview(self):
        short = SmoothTracker([[0, 0], [8, 0]])
        long = SmoothTracker([[0, 0], [20, 0]])
        for _ in range(20):
            at_end = short.update([7.4, .12], 0., .3, .05)
            on_road = long.update([7.4, .12], 0., .3, .05)
            self.assertAlmostEqual(at_end['steer'], on_road['steer'])
        self.assertEqual(at_end['desired_speed_mps'], 0.)

    def test_no_derivative_kick_at_constant_measured_speed(self):
        tracker = SmoothTracker([[0, 0], [60, 0]], target_kph=12)
        for dt in [.04, .09, .05, .1]:
            cmd = tracker.update([0., 0.], 0., 0., dt)
            self.assertEqual(tracker.measured_acceleration, 0.)
            self.assertGreaterEqual(cmd['acceleration_command_mps2'], 0.)
            self.assertEqual(cmd['brake'], 0.)

    def test_unbounded_timing_and_duplicate_geometry_are_rejected(self):
        with self.assertRaises(ValueError):SmoothTracker([[0,0],[0,0]])
        tracker=SmoothTracker([[0,0],[10,0]])
        with self.assertRaises(ValueError):tracker.update([0,0],0,1.,1.)


if __name__=='__main__':unittest.main()

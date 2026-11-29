import unittest
import numpy as np
from simulator_control.smooth_tracking import SmoothTracker


class SmoothTrackingTest(unittest.TestCase):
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

    def test_unbounded_timing_and_duplicate_geometry_are_rejected(self):
        with self.assertRaises(ValueError):SmoothTracker([[0,0],[0,0]])
        tracker=SmoothTracker([[0,0],[10,0]])
        with self.assertRaises(ValueError):tracker.update([0,0],0,1.,1.)


if __name__=='__main__':unittest.main()

import base64
import unittest

import cv2
import numpy as np
from quality_estimation.ros_event_monitor import render_hud


class JointSceneViewTest(unittest.TestCase):
    def setUp(self):
        camera = np.full((720, 1280, 3), 65, dtype=np.uint8)
        self.source = {'data': cv2.imencode('.jpg', camera)[1].tobytes()}
        mask = np.zeros((360, 640), dtype=np.uint8)
        mask[250:310, 290:360] = 2
        png = cv2.imencode('.png', mask)[1]
        self.scene = dict(estimated_iou=.3, cutoff=.5, review_candidate=True,
                          appearance_group=0, outside_reference=False, priority_percentile=.70,
                          error_means=[.5, .25, .03], marking_class_mask_png=base64.b64encode(png).decode())
        self.response = dict(scene_review=self.scene, prediction={'review_score': .24})
        self.status = dict(scene_monitor_sha256='frozen', perception_release='r4',
                           recording=False, recording_entry_score=.767, source_age_seconds=.2)

    def view(self, mode, response):
        return cv2.imdecode(np.frombuffer(render_hud(self.source, response, self.status, mode), np.uint8), 1)

    def test_scored_mask_is_separate_from_both_camera_views(self):
        for mode in ('live_rgb', 'paired_prediction'):
            view = self.view(mode, self.response)
            self.assertLess(np.abs(view[200, 500].astype(int) - 65).max(), 5)
            self.assertGreater(int(view[488, 680, 2]), 200)
            self.assertLess(int(view[488, 680, 0]), 75)
            self.assertLess(int(view[510, 720].max()), 12)

    def test_stale_mask_and_score_clear_even_if_the_camera_still_updates(self):
        self.status['source_age_seconds'] = 2.1
        stale = self.view('live_rgb', self.response)
        waiting = self.view('live_rgb', None)
        np.testing.assert_array_equal(stale, waiting)

    def test_recorder_status_does_not_change_scene_eligibility_or_mask(self):
        buffered = self.view('paired_prediction', self.response)
        self.status.update(recording=True, predicted_failure_episode_active=True)
        recording = self.view('paired_prediction', self.response)
        np.testing.assert_array_equal(buffered[:550], recording[:550])
        np.testing.assert_array_equal(buffered[570:, :640], recording[570:, :640])
        self.assertGreater(np.sum(buffered[600:, 650:] != recording[600:, 650:]), 1000)

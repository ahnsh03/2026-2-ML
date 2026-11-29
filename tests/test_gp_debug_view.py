import base64
import unittest
import cv2
import numpy as np
from quality_estimation.ros_event_monitor import render_hud


class DebugViewTest(unittest.TestCase):
    def fixture(self):
        rgb=np.full((720,1280,3),(100,40,20),np.uint8)
        ok,jpeg=cv2.imencode('.jpg',rgb);self.assertTrue(ok)
        ok,mask=cv2.imencode('.png',np.ones((360,640),np.uint8));self.assertTrue(ok)
        response=dict(marking_class_mask_png=base64.b64encode(mask).decode(),
            prediction=dict(estimated_iou=.7,interval90_lower=.5,interval90_upper=.9,
                quality_predictive_scale=.1,review_score=.3,error_task_scores=[.1,.2,.3],
                predicted_weather=0,predicted_lighting=0,environment_cluster=1,environment_ood=False),
            acquisition=dict(information_gain_nats=.4,pending_audit_labels=2))
        status=dict(source_age_seconds=.3,recording=False,recording_entry_score=.5,
            episodes=0,failure_review_requests=0,GT_audit_requests=0)
        return jpeg.tobytes(),response,status

    def test_live_RGB_does_not_receive_a_mask_from_an_older_frame(self):
        data,response,status=self.fixture();source=dict(data=data)
        original=cv2.imdecode(np.frombuffer(data,np.uint8),1)
        live=cv2.imdecode(np.frombuffer(render_hud(source,response,status,'live_rgb'),np.uint8),1)
        paired=cv2.imdecode(np.frombuffer(render_hud(source,response,status,'paired_prediction'),np.uint8),1)
        expected=cv2.resize(original,(960,540),interpolation=cv2.INTER_AREA)[200,300]
        self.assertLess(float(np.abs(live[265,300].astype(float)-expected).max()),5)
        self.assertGreater(float(np.abs(paired[265,300].astype(float)-expected).max()),30)
        self.assertFalse(np.array_equal(live[480,800],live[265,300]))

    def test_unknown_view_mode_is_rejected(self):
        data,response,status=self.fixture()
        with self.assertRaises(ValueError):render_hud(dict(data=data),response,status,'mixed_unlabeled')


if __name__=='__main__':unittest.main()

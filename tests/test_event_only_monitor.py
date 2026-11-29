from pathlib import Path
import hashlib,json,tempfile,unittest
from quality_estimation.camera_udp import utc
from quality_estimation.event_monitor import EventOnlyMonitor


class EventOnlyMonitorTest(unittest.TestCase):
    def make(self,root,audit=False,continuous=False):
        identity=dict(checkpoint_sha256='a'*64)
        context=dict(perception_identity=identity,bundle_manifest_sha256='b'*64)
        policy=dict(version='review-recording-policy-1',perception_checkpoint_sha256='a'*64,
                    bundle_manifest_sha256='b'*64,entry_score=.5,consecutive_frames=2,
                    cooldown_seconds=30,maximum_prediction_gap_seconds=3)
        if continuous:policy.update(continuous_failure_recording=True,cooldown_seconds=0,exit_score=.2,exit_consecutive_frames=3)
        acquisition=dict(enabled=audit,perception_checkpoint_sha256='a'*64,bundle_manifest_sha256='b'*64,
                         information_gain_threshold_nats=.2)
        return EventOnlyMonitor(root,context,policy,acquisition,
                                dict(mode='supported_utility',beta=0),minimum_free_bytes=0,enable_gt_audit=audit)

    def frame(self,core,elapsed,score=0,ig=0):
        data=b'declared-mock-JPEG-for-recorder-unit-test'+str(elapsed).encode()
        core.observe(data,dict(received_utc=utc(),ros_header_seq=int(elapsed*10)),elapsed)
        src=core.latest_frame()
        response=dict(source_id=src['source_id'],perception_identity=core.identity,
            bundle_manifest_sha256=core.bundle,rgb_sha256=hashlib.sha256(data).hexdigest(),
            prediction=dict(estimated_iou=.8,quality_predictive_scale=.1,
                interval90_lower=.6,interval90_upper=.9,review_score=score,utility_latent_sd=.1,
                error_task_scores=[score,0,0]),acquisition=dict(information_gain_nats=ig))
        return core.accept(response,src,elapsed+.1)

    def test_idle_rgb_is_never_written_and_failure_clip_preserves_originals(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)/'session';core=self.make(root)
            self.frame(core,0);self.frame(core,1)
            self.assertEqual(list(root.rglob('*.jpg')),[])
            self.assertEqual((root/'review/predictions.jsonl').read_text(),'')
            self.frame(core,2,score=.9);event=self.frame(core,3,score=.9)
            self.assertTrue(event['accepted']);self.assertFalse(event['audit'])
            self.assertGreater(len(list(root.rglob('*.jpg'))),0)
            core.tick(14);self.assertFalse(core.status()['recording'])
            core.close()
            directory=root/'archive/events/episode_00001'
            rows=[json.loads(v)for v in (directory/'frames.jsonl').read_text().splitlines()]
            for row in rows:
                self.assertEqual(hashlib.sha256((directory/row['image']).read_bytes()).hexdigest(),row['sha256'])
            self.assertEqual(json.loads((root/'status.json').read_text())['idle_RGB_files_written'],0)

    def test_uncertain_normal_frame_is_labeled_gt_audit_not_failure(self):
        with tempfile.TemporaryDirectory()as tmp:
            core=self.make(Path(tmp)/'session',audit=True)
            self.frame(core,0,ig=.5);event=self.frame(core,1,ig=.5)
            self.assertTrue(event['audit']);self.assertTrue(event['accepted'])
            self.assertEqual(core.status()['failure_review_requests'],0)
            self.assertEqual(core.status()['GT_audit_requests'],1)
            self.assertEqual(event['event']['metadata']['recording_purpose'],'GT_label_acquisition_not_failure')
            core.close()

    def test_stale_model_results_cannot_trigger_recording(self):
        with tempfile.TemporaryDirectory()as tmp:
            core=self.make(Path(tmp)/'session')
            self.frame(core,0)
            source=core.latest_frame();response=dict(core.last_prediction)
            self.assertIsNone(core.accept(response,source,10))
            self.assertEqual(core.status()['stale_predictions_rejected'],1)
            self.assertEqual(core.status()['episodes'],0);core.close()

    def test_other_model_or_other_pixels_are_rejected(self):
        with tempfile.TemporaryDirectory()as tmp:
            core=self.make(Path(tmp)/'session');self.frame(core,0)
            response=dict(core.last_prediction,rgb_sha256='c'*64)
            with self.assertRaises(ValueError):core.accept(response,core.latest_frame(),.2)
            self.assertEqual(core.status()['episodes'],0);core.close()

    def test_persistent_failure_rolls_segments_without_a_cooldown_hole(self):
        with tempfile.TemporaryDirectory()as tmp:
            core=self.make(Path(tmp)/'session',continuous=True)
            for second in range(61):
                self.frame(core,second,score=.9)
                core.tick(second+.2)
                if second>=1:self.assertTrue(core.status()['recording'])
            self.assertEqual(core.status()['failure_review_requests'],1)
            self.assertGreaterEqual(core.status()['continuation_segments'],2)
            for second in range(61,64):self.frame(core,second,score=0.)
            self.assertFalse(core.status()['predicted_failure_episode_active'])
            core.tick(75);self.assertFalse(core.status()['recording'])
            core.close()

    def test_recorded_anchor_has_a_separate_planning_acknowledgment(self):
        with tempfile.TemporaryDirectory()as tmp:
            core=self.make(Path(tmp)/'session');self.frame(core,0,score=.9);self.frame(core,1,score=.9)
            request=core.next_label_commit()
            self.assertIsNotNone(request)
            with self.assertRaises(ValueError):
                core.label_commit_finished(request['source_id'],dict(GT_labels_observed=True,changes_predictive_mean=True))
            core.label_commit_finished(request['source_id'],dict(GT_labels_observed=False,changes_predictive_mean=False))
            self.assertIsNone(core.next_label_commit());core.close()

    def test_default_launch_does_not_save_uncertain_normal_frames(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            prototype=self.make(root/'explicit-audit',audit=True)
            core=EventOnlyMonitor(root/'default',prototype.context,prototype.recording_policy,
                prototype.audit_policy,prototype.review_policy,minimum_free_bytes=0)
            prototype.close()
            for second in range(8):self.frame(core,second,score=0.,ig=10.)
            self.assertFalse(core.status()['GT_audit_recording_enabled'])
            self.assertEqual(core.status()['GT_audit_requests'],0)
            self.assertEqual(list((root/'default').rglob('*.jpg')),[])
            self.frame(core,8,score=.9,ig=10.);self.frame(core,9,score=.9,ig=10.)
            self.assertEqual(core.status()['failure_review_requests'],1)
            core.close()


if __name__=='__main__':unittest.main()

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from quality_estimation.camera_udp import utc
from quality_estimation.event_recording import ClipRecorder, ReviewTrigger,recording_priority


class ReviewRecordingTests(unittest.TestCase):
    def test_recording_gate_uses_the_same_gp_exploitation_priority_as_review(self):
        prediction=dict(review_score=.3,utility_latent_sd=.2)
        self.assertAlmostEqual(recording_priority(prediction,dict(mode='supported_utility',beta=.5)),.4)
        self.assertAlmostEqual(recording_priority(prediction,dict(mode='quality_probability',beta=0)),.3)
    def policy(self):
        context = dict(perception_checkpoint_sha256='a'*64, bundle_manifest_sha256='b'*64)
        return dict(version='review-recording-policy-1', **context, entry_score=.6,
                    consecutive_frames=2, cooldown_seconds=10., maximum_prediction_gap_seconds=3.), context

    def event(self):
        return dict(version='rgb-review-trigger-1', created_utc=utc(), sample_id='s1')

    def test_gate_needs_consecutive_observations_and_respects_cooldown(self):
        p, c = self.policy(); gate = ReviewTrigger(p, c)
        self.assertIsNone(gate.update('a', .7, 1.))
        self.assertIsNone(gate.update('b', .3, 2.))
        self.assertIsNone(gate.update('c', .8, 3.))
        self.assertEqual(gate.update('d', .8, 4.)['sample_id'], 'd')
        self.assertIsNone(gate.update('e', .8, 5.))
        self.assertIsNone(gate.update('f', .8, 6.))
        self.assertIsNone(gate.update('g', .8, 14.))  # gap resets consecutive count
        self.assertIsNotNone(gate.update('h', .8, 15.))

    def test_model_mismatch_and_nonfinite_scores_fail_closed(self):
        p, c = self.policy()
        with self.assertRaises(ValueError): ReviewTrigger(p, dict(c, bundle_manifest_sha256='z'))
        gate = ReviewTrigger(p, c)
        with self.assertRaises(ValueError): gate.update('a', float('nan'), 1.)

    def test_original_bytes_and_pre_post_membership_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'events'
            recorder = ClipRecorder(root, pre_seconds=2, post_seconds=2, hz=1,
                                    maximum_clip_seconds=6, minimum_free_bytes=0)
            for i in range(4): recorder.observe(bytes([i])*12, dict(ros_header_seq=i), float(i))
            self.assertTrue(recorder.trigger(self.event(), 3.))
            recorder.observe(b'next', dict(ros_header_seq=4), 4.)
            recorder.observe(b'last', dict(ros_header_seq=5), 5.)
            recorder.observe(b'after', dict(ros_header_seq=6), 6.)
            result = recorder.close()
            rows = [json.loads(r) for r in (root/'episode_00001/frames.jsonl').read_text().splitlines()]
            self.assertEqual([r['ros_header_seq'] for r in rows], [1,2,3,4,5])
            self.assertEqual(result['episodes'], 1)
            for row in rows:
                data = (root/'episode_00001'/row['image']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row['sha256'])

    def test_ring_and_disk_quotas_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = ClipRecorder(Path(directory)/'events', pre_seconds=5, post_seconds=2, hz=10,
                                    maximum_clip_seconds=10, maximum_bytes=15,
                                    minimum_free_bytes=0, ring_bytes=20)
            for i in range(5): recorder.observe(b'1234567890', {}, float(i))
            self.assertLessEqual(recorder.ring_size, 20)
            recorder.trigger(self.event(), 4.)
            result = recorder.close()
            self.assertEqual(result['stopped_reason'], 'event_byte_limit')
            self.assertLessEqual(result['original_jpeg_bytes'], 15)

    def test_stale_trigger_does_not_record_an_unrelated_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = ClipRecorder(Path(directory)/'events', minimum_free_bytes=0)
            event = dict(self.event(), created_utc='2000-01-01T00:00:00+00:00')
            self.assertFalse(recorder.trigger(event, 5.))
            self.assertEqual(recorder.close()['episodes'], 0)


if __name__ == '__main__': unittest.main()

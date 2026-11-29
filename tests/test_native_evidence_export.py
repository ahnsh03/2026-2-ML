import unittest

from scripts.experiments.gp_event_20261130.export_operational_evidence import (
    validate_weather, validate_monitor, validate_replay)


def monitor():
    return dict(idle_RGB_files_written=0, uses_ground_truth=False,
        emits_vehicle_commands=False, automatic_training_admission=False,
        GT_audit_recording_enabled=False, GT_audit_requests=0,
        recording_blocked_reason=None, last_error=None, realized_inference_hz=1.99,
        source_to_prediction_latency_seconds=dict(p95=.23))


class NativeEvidenceExportTest(unittest.TestCase):
    def test_success_flag_does_not_hide_recording_after_recovery(self):
        value = dict(verified=True, continuous_bad_condition_rows=59,
            continuous_bad_condition_recording_rows=59,
            normal_settled_recording_rows=10, last_status=monitor())
        with self.assertRaisesRegex(ValueError, 'recovery'):
            validate_weather(value)
        value['normal_settled_recording_rows'] = 0
        validate_weather(value)

    def test_event_only_success_cannot_hide_blocked_or_slow_monitor(self):
        value = monitor()
        value['recording_blocked_reason'] = 'volume full'
        with self.assertRaises(ValueError):
            validate_monitor(value)
        value = monitor()
        value['source_to_prediction_latency_seconds']['p95'] = float('nan')
        with self.assertRaises(ValueError):
            validate_monitor(value)

    def test_anchor_replay_cannot_claim_all_idle_frames(self):
        value = dict(verified=True, anchors=3, GT_used=False,
            predictive_mean_updated=False, all_idle_frames_replayed=True,
            maximum_absolute_differences=dict(features=0, predictions=0))
        with self.assertRaises(ValueError):
            validate_replay(value)
        value['all_idle_frames_replayed'] = False
        validate_replay(value)

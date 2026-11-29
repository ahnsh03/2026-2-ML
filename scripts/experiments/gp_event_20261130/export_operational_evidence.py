"""Export explicitly whitelisted native observer evidence, excluding RGB ledgers.

Checks the temporal outcomes as well as success flags. Historical failed checks
are reported separately and cannot be used to pass the final operational gate.
"""
from pathlib import Path
import argparse
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from common.bridge import sha256_file


def read(path):
    return json.loads(Path(path).read_text())


def monitor_summary(value):
    names = ['perception_release', 'quality_columns', 'review_columns',
        'realized_inference_hz', 'episodes', 'received_messages', 'ingested_frames',
        'latest_slot_overwrites', 'scored_frames', 'failure_review_requests',
        'GT_audit_requests', 'GT_audit_recording_enabled', 'continuation_segments',
        'event_raw_bytes', 'idle_RGB_files_written', 'stale_predictions_rejected',
        'source_to_prediction_latency_seconds', 'recording_blocked_reason',
        'last_error', 'uses_ground_truth', 'emits_vehicle_commands',
        'automatic_training_admission']
    return {k: value[k] for k in names}


def validate_monitor(value):
    p95 = value['source_to_prediction_latency_seconds']['p95']
    if (value['idle_RGB_files_written'] != 0 or value['uses_ground_truth']
            or value['emits_vehicle_commands'] or value['automatic_training_admission']
            or value['GT_audit_recording_enabled'] or value['GT_audit_requests']
            or value['recording_blocked_reason'] is not None
            or value['last_error'] is not None
            or not math.isfinite(p95) or not 0 <= p95 <= 1
            or value['realized_inference_hz'] < 1.5):
        raise ValueError('final monitor failed latency, identity-free input or event-only semantics')


def validate_weather(value):
    bad = value['continuous_bad_condition_rows']
    if (not value['verified'] or bad < 40
            or value['continuous_bad_condition_recording_rows'] != bad
            or value['normal_settled_recording_rows'] != 0):
        raise ValueError('failed native recovery or persistent recording check')
    validate_monitor(value['last_status'])


def validate_replay(value):
    if (not value['verified'] or value['anchors'] < 1
            or value['GT_used'] or value['predictive_mean_updated']
            or value['all_idle_frames_replayed']
            or any(not math.isfinite(v) or v > 1e-10 or v < 0
                   for v in value['maximum_absolute_differences'].values())):
        raise ValueError('retained-anchor replay differs or overclaims idle/GT replay')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--sessions', type=Path, required=True)
    p.add_argument('--drive', type=Path, required=True)
    p.add_argument('--video-receipt', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the previous operational export')
    s = a.study
    native = read(s / 'reports/final_native_operational_complete.json')
    weather = read(s / 'reports/final_failure_only_op2_observer.json')
    historical = read(s / 'reports/final_failure_only_observer.json')
    validate_weather(weather)
    if not native['observer_stopped'] or not native['vehicle_restored_keyboard_park']:
        raise ValueError('seal observer and restore vehicle before publishing')
    sources = {}
    sessions = {}
    from quality_estimation.event_runtime import event_runtime
    repo = Path(__file__).resolve().parents[3]
    runtime, _ = event_runtime(repo / 'models/online/gp-event-20261130-op2.json')
    for kind in ['weather', 'demo']:
        item = native[kind]
        root = a.sessions / ('final_op2_events' if kind == 'weather' else 'final_demo_retry1_events') / item['session_name']
        status = read(root / 'status.json')
        if status.get('status') != 'stopped':
            raise ValueError('unsealed native session')
        validate_monitor(status)
        context = read(root / 'review/context.json')['service_context']
        if (context['perception_identity'] != runtime['perception_identity']
                or context['bundle_manifest_sha256'] != runtime['bundle_manifest_sha256']
                or sha256_file(root / 'event_policy.json') != runtime['recording_policy_sha256']):
            raise ValueError('native evidence belongs to a different model or operational policy')
        label = 'failure_only_op2' if kind == 'weather' else 'demo_retry1'
        replay_path = s / 'reports' / ('final_' + label + '_anchor_replay.json')
        corpus_path = s / 'event_corpora' / label / 'receipt.json'
        replay, corpus = read(replay_path), read(corpus_path)
        validate_replay(replay)
        if (corpus['unexpected_idle_image_files'] != 0
                or not corpus['every_RGB_file_belongs_to_a_model_bound_triggered_clip']
                or corpus['RGB_bytes_copied'] != 0 or corpus['GT_available']):
            raise ValueError('corpus violates event-only GT-pending semantics')
        sources[kind] = dict(status_sha256=sha256_file(root / 'status.json'),
            corpus_sha256=sha256_file(corpus_path), replay_sha256=sha256_file(replay_path),
            recording_policy_sha256=sha256_file(root / 'event_policy.json'))
        sessions[kind] = dict(monitor=monitor_summary(status), replay=replay, corpus=corpus)
        sessions[kind]['inference_environment'] = {k: context[k] for k in [
            'perception_identity', 'bundle_manifest_sha256', 'gpu', 'torch',
            'python', 'numpy', 'opencv', 'scipy', 'numerical_execution',
            'implementation_sha256', 'code_git_head']}
    drive = read(a.drive / 'completion.json')
    if (not drive['completed'] or drive['error'] is not None
            or not drive['restoration']['verified'] or drive['distance_m'] < 490
            or drive['cruise_standstill_samples'] != 0 or drive['maximum_cte_m'] > 1):
        raise ValueError('continuous driving or restoration gate failed')
    video = read(a.video_receipt)
    if (video['initial_status']['perception_release'] != weather['last_status']['perception_release']
            or abs(video['QA']['encoded_duration_seconds'] / video['recorder_wall_seconds'] - 1) > .1):
        raise ValueError('video changed model or real-time duration')
    output = dict(version='public-native-GP-event-evidence-1',
        runtime='gp-event-20261130-op2', native_completed_utc=native['utc'],
        historical_failed_policy_check={k: historical[k] for k in ['verified',
            'normal_settled_recording_rows', 'continuous_bad_condition_rows',
            'continuous_bad_condition_recording_rows']},
        final_weather_check={k: weather[k] for k in ['verified',
            'normal_settled_recording_rows', 'continuous_bad_condition_rows',
            'continuous_bad_condition_recording_rows']},
        sessions=sessions,
        drive={k: drive[k] for k in ['completed', 'rows', 'distance_m',
            'maximum_cte_m', 'maximum_speed_mps', 'cruise_rows',
            'cruise_speed_std_mps', 'cruise_standstill_samples',
            'driver_emits_vehicle_commands', 'observer_emits_vehicle_commands']},
        video=dict({k: video[k] for k in ['version', 'process_started_utc',
            'encoder_stopped_utc', 'recorder_wall_seconds',
            'video_sha256', 'ffmpeg_version', 'ffmpeg_binary_sha256']},
            QA=video['QA']),
        source_evidence=sources, source_sha256=sha256_file(Path(__file__)),
        actual_human_wheel_test=False, actual_40_series_GPU_test=False,
        scope='5070Ti/26R1 native ROS; a separate research driver supplied motion. '
              'Latency excludes exposure and rejected results. Replay covers only '
              'retained trigger anchors. No online GT or automatic training admission.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print('Validated native evidence exported')


if __name__ == '__main__':
    main()

"""Presentation view for the joint scene GP and the model-bound event recorder."""
import base64

import cv2
import numpy as np


PALETTE = np.uint8([[0, 0, 0], [250, 250, 250], [40, 205, 255], [95, 95, 255]])


def render_scene_hud(source, response, status, image_mode):
    canvas = np.full((720, 1280, 3), (32, 27, 23), np.uint8)
    ink, subtle, accent = (243, 241, 234), (183, 177, 162), (202, 224, 108)
    amber = (86, 194, 255)

    def text(value, x, y, size=.61, color=ink, weight=1):
        cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    text('CURVE  /  Scene review monitor', 20, 38, .88, ink, 2)
    joint = status.get('quality_columns') == 28 and status.get('review_columns') == 28
    model_label = 'GP cycle 3' if joint else 'm-v6'
    text(model_label + '  /  joint GP  /  28 features', 875, 35, .62, subtle)
    if source:
        rgb = cv2.imdecode(np.frombuffer(source['data'], np.uint8), cv2.IMREAD_COLOR)
        if rgb is not None:
            canvas[65:542, 12:860] = cv2.resize(rgb, (848, 477), interpolation=cv2.INTER_AREA)
    cv2.rectangle(canvas, (23, 76), (182, 106), (23, 23, 23), -1)
    text('Front camera', 35, 98, .56)
    cv2.rectangle(canvas, (515, 324), (849, 533), (0, 0, 0), -1)
    text(model_label + ' prediction', 525, 346, .55, ink)
    scene = response.get('scene_review') if response else None
    age = status.get('source_age_seconds')
    recent = response is not None and age is not None and age <= 2
    fresh = scene is not None and recent
    if fresh:
        mask = cv2.imdecode(np.frombuffer(base64.b64decode(scene['marking_class_mask_png']), np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (360, 640) or mask.max() >= len(PALETTE):
            raise ValueError('Invalid m-v6 class mask in scene monitor response')
        canvas[350:530, 522:842] = PALETTE[cv2.resize(mask, (320, 180), interpolation=cv2.INTER_NEAREST)]
        if not mask.any():
            text('No markings predicted', 553, 445, .56, subtle)
    else:
        text('Awaiting a fresh prediction', 528, 444, .55, subtle)
    x = 887
    text('Estimated lane IoU', x, 89, .78, ink, 2)
    if fresh:
        color = amber if scene['review_candidate'] else accent
        text(f"{scene['estimated_iou']:.3f}", x, 158, 1.90, color, 3)
        text(f"Review below {scene['cutoff']:.2f}", x, 200, .73)
        group = scene['appearance_group']
        band = ('Darker', 'Darker', 'Middle', 'Brighter', 'Brighter')[group]
        appearance = 'Outside reference range' if scene['outside_reference'] else f'{band} appearance (group {group})'
        text(appearance, x, 232, .59, subtle)
        cv2.line(canvas, (x, 258), (1252, 258), (75, 70, 61), 1)
        text('Review priority', x, 302, .78, ink, 2)
        text(f"{100 * scene['priority_percentile']:.1f} / 100", x, 356, 1.1, ink, 2)
        text('Percentile on calibration frames', x, 389, .55, subtle)
        if 'quality_latent_sd' in scene:
            text(f"GP latent SD  {scene['quality_latent_sd']:.3f} IoU", x, 415, .52, subtle)
        text('Predicted error scores', x, 443, .63)
        for i, (name, value) in enumerate(zip(('Near lanes', 'Far lanes', 'Upper image + hood'), scene['error_means'])):
            y = 477 + i * 30
            text(name, x, y, .57, subtle)
            text(f'{value:.2f}', 1170, y, .59)
    else:
        message = 'Scene inference unavailable' if response and response.get('scene_review_error') else 'Waiting for camera / inference'
        text(message, x, 150, .60, subtle)
    cv2.line(canvas, (16, 563), (1262, 563), (75, 70, 61), 1)
    text('SCENE REVIEW  /  JOINT GP', 22, 597, .57, subtle)
    text('EVENT RECORDER  /  ' + status.get('perception_release', 'unknown'), 664, 597, .57, subtle)
    decision = 'Waiting for fresh input'
    if fresh:
        decision = 'Candidate for review' if scene['review_candidate'] else 'Above review cutoff'
        if scene['estimated_iou'] == scene['cutoff']:
            decision = 'At review cutoff'
    text(decision, 20, 642, .88, amber if fresh and scene['review_candidate'] else accent, 2)
    recorder = 'Buffering in memory'
    if status.get('recording_blocked_reason'):
        recorder = 'Recording blocked'
    elif status.get('recording'):
        recorder = 'Saving event clip' if status.get('predicted_failure_episode_active') else 'Saving post-event context'
        if status.get('recording_purposes') == ['GT_label_acquisition_not_failure']:
            recorder = 'Saving audit clip'
    elif status.get('predicted_failure_episode_active'):
        recorder = 'Waiting to save clip'
    elif not recent:
        recorder = 'Waiting for fresh input'
    text(recorder, 663, 642, .81, amber if status.get('recording') else ink, 2)
    detail = 'Camera and mask share one scored frame.' if image_mode == 'paired_prediction' else 'Inset shows the latest scored frame.'
    text(detail, 22, 686, .52, subtle)
    if status.get('last_error') or status.get('recording_blocked_reason'):
        message = status.get('recording_blocked_reason') or status['last_error']
        text(str(message)[:50], 665, 686, .52, amber)
    elif recent:
        text(f"Recorder score {response['prediction']['review_score']:.3f}   /   Entry {status['recording_entry_score']:.3f}", 665, 686, .56, subtle)
    ok, data = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError('Scene HUD encode failed')
    return data.tobytes()

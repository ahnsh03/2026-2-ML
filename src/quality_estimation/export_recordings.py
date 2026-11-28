"""Export verified event JPEG clips as derived MP4s; originals remain unchanged."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--fps', type=float, default=10.)
    a = p.parse_args()
    if a.width < 320 or a.width > 1280 or a.width % 32 or not 1 <= a.fps <= 30:
        raise ValueError('bounded16:9 export geometry and rate required')
    if a.output.exists(): raise ValueError('use a new export directory')
    a.output.mkdir(parents=True)
    height = a.width*9//16
    results = []
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for root in sorted((a.session/'archive/events').glob('episode_*')):
        if not (root/'clip.json').exists():
            results.append(dict(episode=root.name, status='incomplete_not_exported'))
            continue
        rows = [json.loads(v) for v in (root/'frames.jsonl').read_text().splitlines()]
        receipt = json.loads((root/'clip.json').read_text())
        if len(rows) != receipt['frames'] or not rows or len(rows) > 5000:
            raise ValueError('clip frame inventory differs or is unbounded')
        times = np.array([v['receiver_elapsed_seconds'] for v in rows], float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or times[-1]-times[0] > 120:
            raise ValueError('invalid clip arrival times')
        files = []
        for row in rows:
            path = (root/row['image']).resolve()
            path.relative_to(root.resolve())
            if sha(path) != row['sha256'] or path.stat().st_size != row['bytes']:
                raise ValueError('original clip bytes changed')
            files.append(path)
        ticks = np.arange(0., times[-1]-times[0]+.5/a.fps, 1/a.fps)+times[0]
        take = np.maximum(0, np.searchsorted(times, ticks, side='right')-1)
        destination = a.output/(root.name+'.mp4')
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (a.width,height))
        if not writer.isOpened(): raise RuntimeError('MP4 encoder unavailable')
        prior_index = None
        try:
            for index in take:
                if prior_index != int(index):
                    image = cv2.imread(str(files[int(index)]))
                    if image is None or image.shape != (720,1280,3): raise ValueError('clip camera geometry differs')
                    resized = cv2.resize(image,(a.width,height),interpolation=cv2.INTER_AREA)
                    prior_index = int(index)
                writer.write(resized)
        finally: writer.release()
        check = cv2.VideoCapture(str(destination))
        decoded = 0
        while True:
            ok, frame = check.read()
            if not ok: break
            if frame.shape != (height,a.width,3): raise ValueError('encoded video geometry differs')
            decoded += 1
        check.release()
        if decoded != len(take): raise ValueError('encoded video frame count differs')
        results.append(dict(episode=root.name,status='verified',video=destination.name,
            source_frames=len(rows),encoded_frames=decoded,width=a.width,height=height,fps=a.fps,
            arrival_duration_seconds=float(times[-1]-times[0]),clip_end_reason=receipt['reason'],
            original_frames_manifest_sha256=sha(root/'frames.jsonl'),original_clip_receipt_sha256=sha(root/'clip.json'),
            video_sha256=sha(destination),resampling='causal previous-frame hold on receiver arrival clock; ROS exposure timing not assumed'))
    report = dict(clips=results,controlled_fixture=(a.session/'CONTROLLED_FIXTURE.json').exists(),
                  original_files_modified=False,source_sha256=sha(Path(__file__)))
    (a.output/'export.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False))


if __name__ == '__main__': main()

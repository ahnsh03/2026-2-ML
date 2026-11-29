"""Export a zero-copy, GT-pending RGB corpus from completed event clips."""
from pathlib import Path
import argparse
import json

from common.bridge import sha256_file
from quality_estimation.camera_udp import jpeg_size


def read(path):
    return json.loads(path.read_text())


def export(session, data_root, output):
    session, data_root, output = Path(session).resolve(), Path(data_root).resolve(), Path(output)
    if output.exists():
        raise ValueError('preserve an exported source manifest')
    status = read(session / 'status.json')
    if status.get('status') != 'stopped':
        raise ValueError('seal the observer before exporting the corpus')
    context = read(session / 'review/context.json')
    by_id, duplicate_files, verified_bytes = {}, 0, 0
    for manifest in sorted((session / 'archive/events').glob('episode_*/frames.jsonl')):
        receipt = read(manifest.parent / 'clip.json')
        if not receipt['original_bytes_preserved'] or receipt['uses_ground_truth']:
            raise ValueError('expected original GT-free event clips')
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        if len(rows) != receipt['frames']:
            raise ValueError('clip frame count changed')
        for row in rows:
            path = (manifest.parent / row['image']).resolve()
            path.relative_to(session)
            relative = str(path.relative_to(data_root))
            if sha256_file(path) != row['sha256'] or path.stat().st_size != row['bytes']:
                raise ValueError('original RGB bytes changed')
            if jpeg_size(path.read_bytes()) != (1280,720):
                raise ValueError('event camera geometry changed')
            verified_bytes += row['bytes']
            sid = row['source_id']
            if sid in by_id:
                duplicate_files += 1
                if by_id[sid]['expected_sha256']['rgb'] != row['sha256']:
                    raise ValueError('overlapping clips changed the same source frame')
                by_id[sid]['event_episodes'].append(manifest.parent.name)
                continue
            by_id[sid] = dict(sample_id=sid,image=relative,view='front',original_hw=[720,1280],
                expected_sha256=dict(rgb=row['sha256']),parent_session_id=session.name,
                source_role='online_event_GT_pending',receiver_elapsed_seconds=row['receiver_elapsed_seconds'],
                received_utc=row['received_utc'],ros_header_seq=row['ros_header_seq'],
                ros_stamp_seconds=row['ros_stamp_seconds'],ros_stamp_nanoseconds=row['ros_stamp_nanoseconds'],
                ros_frame_id=row['ros_frame_id'],event_episodes=[manifest.parent.name],
                source_rgb_encoding='received_original_jpeg',offline_reencode_forbidden=True,
                GT_available=False,automatic_training_admission=False,
                source_perception_identity=context['perception_identity'])
    rows = sorted(by_id.values(),key=lambda r:(r['receiver_elapsed_seconds'],r['sample_id']))
    output.mkdir(parents=True)
    manifest = output / 'rgb.jsonl'
    manifest.write_text(''.join(json.dumps(row,allow_nan=False)+'\n'for row in rows))
    receipt = dict(version='event-RGB-corpus-1',unique_source_frames=len(rows),
        overlapping_clip_duplicate_files=duplicate_files,physical_JPEG_bytes_verified=verified_bytes,
        RGB_bytes_copied=0,GT_available=False,automatic_training_admission=False,
        source_context_sha256=sha256_file(session/'review/context.json'),
        source_final_status_sha256=sha256_file(session/'status.json'),manifest_sha256=sha256_file(manifest),
        source_sha256=sha256_file(Path(__file__)),
        scope='Original received JPEGs are referenced once without copies or reencoding. GT is still required; exact simulator GT cannot be reconstructed from image headers alone. SDK weather/time are not fabricated from inferred tags.')
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['session','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(export(a.session,a.data_root,a.output)),flush=True)


if __name__=='__main__':main()

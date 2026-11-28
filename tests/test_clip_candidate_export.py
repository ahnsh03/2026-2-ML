import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from common.bridge import sha256_file
from quality_estimation.export_clip_candidates import export


class ClipCandidateExportTests(unittest.TestCase):
    def fixture(self,root):
        def write(path,value):
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        write(root/'archive/archive.json',dict(archive_id='test-archive'))
        write(root/'archive/receiver_done.json',dict(status='stopped'))
        policy=dict(perception_checkpoint_sha256='a'*64,bundle_manifest_sha256='b'*64,test_only=True)
        write(root/'event_policy.json',policy)
        write(root/'review/context.json',dict(event_policy_sha256=sha256_file(root/'event_policy.json'),
            perception_identity=dict(checkpoint_sha256='a'*64),bundle_manifest_sha256=dict(primary='b'*64)))
        folder=root/'archive/events/episode_00001';folder.mkdir(parents=True)
        ok,data=cv2.imencode('.jpg',np.full((720,1280,3),80,np.uint8));self.assertTrue(ok);raw=data.tobytes()
        rows=[]
        for i in range(2):
            name='frame_'+str(i)+'.jpg';(folder/name).write_bytes(raw)
            rows.append(dict(image=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                receiver_elapsed_seconds=float(i),received_utc='2026-01-01T00:00:0'+str(i)+'+00:00',
                ros_header_seq=i,ros_frame_id='Camera-1',ros_stamp_seconds=i,ros_stamp_nanoseconds=0))
        (folder/'frames.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in rows))
        write(folder/'clip.json',dict(frames=2,reason='post_window_complete',
            triggers=[dict(context=dict(perception_checkpoint_sha256='a'*64,bundle_manifest_sha256='b'*64))]))
        return folder

    def test_identical_pixels_from_distinct_captures_preserve_time_and_pending_labels(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);self.fixture(root);output=root/'exports/rgb.jsonl'
            report=export(root,output);rows=[json.loads(v)for v in output.read_text().splitlines()]
            self.assertEqual(len(rows),2);self.assertNotEqual(rows[0]['sample_id'],rows[1]['sample_id'])
            self.assertEqual(rows[0]['duplicate_content_group'],rows[1]['duplicate_content_group'])
            self.assertTrue(all(v['label_status']=='awaiting_ground_truth'and not v['admission_approved']for v in rows))
            self.assertTrue(report['test_only']);self.assertEqual(report['images_copied'],0)
            self.assertFalse(report['GT_masks_created']);self.assertFalse(report['simulator_context_used_as_GT'])

    def test_changed_original_jpeg_cannot_be_indexed(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);folder=self.fixture(root);(folder/'frame_0.jpg').write_bytes(b'changed')
            output=root/'rgb.jsonl'
            with self.assertRaisesRegex(ValueError,'JPEG changed'):export(root,output)
            self.assertFalse(output.exists())

    def test_running_receiver_must_close_before_export(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);self.fixture(root);(root/'archive/receiver_done.json').unlink()
            with self.assertRaisesRegex(ValueError,'stop the receiver'):export(root,root/'rgb.jsonl')


if __name__=='__main__':unittest.main()

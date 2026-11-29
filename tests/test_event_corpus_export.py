from pathlib import Path
import tempfile,json,hashlib,unittest
import cv2,numpy as np
from scripts.experiments.gp_event_20261130.export_event_manifest import export


class EventCorpusTest(unittest.TestCase):
    def fixture(self,root):
        session=root/'session';episode=session/'archive/events/episode_00001';episode.mkdir(parents=True)
        (session/'review').mkdir()
        write=lambda p,v:p.write_text(json.dumps(v))
        write(session/'status.json',dict(status='stopped',idle_RGB_files_written=0))
        identity=dict(checkpoint_sha256='a'*64)
        write(session/'review/context.json',dict(perception_identity=identity,bundle_manifest_sha256=dict(primary='b'*64)))
        ok,jpeg=cv2.imencode('.jpg',np.full((720,1280,3),90,np.uint8));self.assertTrue(ok);data=jpeg.tobytes()
        (episode/'one.jpg').write_bytes(data)
        frame=dict(image='one.jpg',sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),source_id='one',
            receiver_elapsed_seconds=1.,received_utc='2026-11-29T12:00:00+00:00',ros_header_seq=1,
            ros_stamp_seconds=1,ros_stamp_nanoseconds=2,ros_frame_id='Camera-1')
        (episode/'frames.jsonl').write_text(json.dumps(frame)+'\n')
        trigger=dict(context=dict(bundle_manifest_sha256='b'*64,perception_checkpoint_sha256='a'*64),uses_ground_truth=False,automatic_training_admission=False)
        write(episode/'clip.json',dict(original_bytes_preserved=True,uses_ground_truth=False,frames=1,triggers=[trigger]))
        return session,data

    def test_verified_export_references_original_bytes_without_copying(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);session,data=self.fixture(root);out=root/'corpus'
            receipt=export(session,root,out)
            row=json.loads((out/'rgb.jsonl').read_text())
            self.assertEqual(receipt['RGB_bytes_copied'],0)
            self.assertEqual(receipt['dataset_image_files_verified'],1)
            self.assertFalse(receipt['GT_available'])
            self.assertEqual((root/row['image']).read_bytes(),data)
            self.assertTrue(row['offline_reencode_forbidden'])
            self.assertEqual(list(out.glob('*.jpg')),[])

    def test_an_idle_jpeg_outside_triggered_clips_is_detected_independently(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);session,data=self.fixture(root)
            (session/'untriggered.jpg').write_bytes(data)
            with self.assertRaisesRegex(ValueError,'idle RGB'):
                export(session,root,root/'corpus')
            self.assertFalse((root/'corpus').exists())


if __name__=='__main__':unittest.main()

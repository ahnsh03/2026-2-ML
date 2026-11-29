import hashlib
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb,input_transform,validate_source_reencoding


class RGBEncodingTests(unittest.TestCase):
    def test_received_event_jpegs_cannot_be_compressed_again(self):
        for row in [dict(offline_reencode_forbidden=True),dict(source_rgb_encoding='received_original_jpeg')]:
            with self.assertRaisesRegex(ValueError,'native decoding'):
                validate_source_reencoding([row],90)
            validate_source_reencoding([row],None)
        validate_source_reencoding([dict(source_rgb_encoding='native_png')],90)

    def test_roundtrip_preserves_shape_source_and_channel_order(self):
        rgb=np.zeros((80,120,3),np.uint8);rgb[:,:60,0]=220;rgb[:,60:,2]=220
        original=rgb.copy();decoded=jpeg_roundtrip_rgb(rgb,90)
        np.testing.assert_array_equal(original,rgb)
        self.assertEqual(decoded.shape,rgb.shape)
        self.assertGreater(decoded[40,20,0],200);self.assertLess(decoded[40,20,2],10)
        self.assertGreater(decoded[40,100,2],200);self.assertLess(decoded[40,100,0],10)
    def test_invalid_quality_and_pixels_cannot_silently_change_the_input_contract(self):
        for q in [0,101,90.0,True]:
            with self.assertRaises(ValueError):input_transform(q)
        with self.assertRaises(ValueError):jpeg_roundtrip_rgb(np.zeros((10,10,3),float))
    def test_quality_dataset_keeps_gt_and_original_exposure_hash(self):
        try:from quality_estimation.native import NativeSamples,JpegNativeSamples
        except ImportError:self.skipTest('Torch dataset integration runs in the perception image')
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);bgr=np.random.default_rng(31).integers(0,256,(720,1280,3),np.uint8)
            semantic=np.full_like(bgr,127);semantic[400:700,500:520]=255
            for name,data in [('rgb.png',bgr),('semantic.png',semantic)]:self.assertTrue(cv2.imwrite(str(root/name),data))
            hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest()for name in ['rgb.png','semantic.png']}
            row=dict(sample_id='fixture',view='front',image='rgb.png',semantic='semantic.png',original_hw=[720,1280])
            raw=NativeSamples(root,[row])[0];encoded=JpegNativeSamples(root,[row],90)[0]
            np.testing.assert_array_equal(raw['target'],encoded['target'])
            np.testing.assert_array_equal(raw['gt_valid'],encoded['gt_valid'])
            self.assertEqual(raw['pixel_sha256'],encoded['pixel_sha256'])
            self.assertNotEqual(encoded['input_pixel_sha256'],encoded['pixel_sha256'])
            self.assertEqual(raw['geometry'],encoded['geometry'])
            for name,digest in hashes.items():self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest)


if __name__=='__main__':unittest.main()

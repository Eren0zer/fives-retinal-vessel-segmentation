"""Small synthetic fixed-mask/GT controls only; no FIVES or saved QC access."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import audit_gt_train480 as a


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((512,512),bool);self.mask[8:504,8:504]=True
        self.gt=np.zeros((512,512),np.uint8)

    def test_frame_distance_uses_fov_not_artificial_canvas_padding(self):
        self.gt[0,256]=255;before=self.gt.copy()
        result=a.diagnostics(self.mask,self.gt)
        self.assertEqual(result['outside_pixels'],1);self.assertEqual(result['outside_more_than_2px512'],1)
        self.assertEqual(result['max_outside_distance_px512'],8.)
        self.assertEqual(result['deep_on_outer_frame'],1)
        self.assertTrue(np.array_equal(before,self.gt))

    def test_empty_gt_and_exactly_two_pixels_have_clear_meaning(self):
        self.assertEqual(a.diagnostics(self.mask,self.gt)['outside_fraction'],0.)
        self.gt[6,256]=255
        result=a.diagnostics(self.mask,self.gt)
        self.assertEqual(result['outside_pixels'],1);self.assertEqual(result['outside_more_than_2px512'],0)
        self.assertEqual(result['outside_away_from_outer_frame'],1)

    def test_invalid_grid_or_nonbinary_gt_blocked(self):
        with self.assertRaises(ValueError):a.diagnostics(np.zeros((512,512),bool),self.gt)
        bad=self.gt.copy();bad[20,20]=127
        with self.assertRaises(ValueError):a.diagnostics(self.mask,bad)

    def test_fixed_mask_png_and_bool_hash_checked_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'masks').mkdir();path=root/'masks/a.png'
            Image.fromarray(self.mask.astype(np.uint8)*255).save(path)
            ref=dict(mask='masks/a.png',mask_png_sha256=a.file_sha256(path),
                fov_trace=dict(mask_sha256=a.rgb_audit.array_hash(self.mask),screening_pass=True,geometry_pass=True))
            self.assertTrue(np.array_equal(a.read_fixed_mask(ref,root),self.mask))
            ref['fov_trace']['mask_sha256']='changed'
            with self.assertRaisesRegex(ValueError,'hash/geometry'):a.read_fixed_mask(ref,root)
            ref['mask_png_sha256']='changed'
            with self.assertRaisesRegex(ValueError,'PNG hash'):a.read_fixed_mask(ref,root)

    def test_fixed_mask_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'Redirected'):
                a.read_fixed_mask(dict(mask='../bad.png'),Path(folder))

    def test_bad_fixed_mask_stops_before_gt_read(self):
        rgb=np.zeros((512,512,3),np.uint8);source=dict(sha256='rgb',bytes=1,mtime_ns=2)
        ref=dict(source_rgb_file=source,source_rgb512_sha256=a.rgb_audit.array_hash(rgb))
        with patch.object(a.rgb_audit,'read_source',return_value=(rgb,source)), \
             patch.object(a,'read_fixed_mask',side_effect=ValueError('bad fixed mask')),patch.object(a,'read_gt') as read:
            with self.assertRaisesRegex(ValueError,'bad fixed mask'):a.pair(dict(file='a.png'),ref)
            read.assert_not_called()

    def test_rgba_opaque_safe_nonopaque_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'GT.png';gt=np.zeros((32,32),np.uint8);gt[8:16,8:16]=255
            rgba=np.dstack((gt,gt,gt,np.full_like(gt,255)));Image.fromarray(rgba).save(path)
            read,info=a.read_gt(path,a.file_sha256(path),gt.shape)
            self.assertTrue(np.array_equal(read,gt));self.assertEqual(info['alpha_min'],255)
            rgba[0,0,3]=0;Image.fromarray(rgba).save(path)
            with self.assertRaisesRegex(ValueError,'Nonopaque'):a.read_gt(path,a.file_sha256(path),gt.shape)

    def test_gt_hash_or_alignment_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'GT.png';Image.fromarray(self.gt).save(path)
            with self.assertRaisesRegex(ValueError,'hash changed'):a.read_gt(path,'wrong',self.gt.shape)
            with self.assertRaisesRegex(ValueError,'aligned'):a.read_gt(path,a.file_sha256(path),(256,256))


if __name__=='__main__':unittest.main(verbosity=2)

"""Synthetic replay/GT QC checks. No FIVES, checkpoints or saved QC are read."""
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import audit_d_fov_train480_gt as qc
from fov_ransac_candidate_v3 import detect_fov


class OfflineGTChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        yy,xx=np.ogrid[:256,:256]
        cls.rgb=np.full((256,256,3),(3,1,4),np.uint8)
        cls.rgb[(xx-127.5)**2+(yy-127.5)**2 <=125**2]=(100,50,30)
        cls.mask,cls.trace=detect_fov(cls.rgb)
        if not cls.trace['geometry_pass']:raise AssertionError(cls.trace['failures'])

    def test_recorded_trace_replays_identical_mask_without_rng_use(self):
        state=np.random.get_state()
        mask=qc.replay_mask(self.rgb,json.loads(json.dumps(self.trace)))
        np.testing.assert_array_equal(mask,self.mask)
        after=np.random.get_state()
        np.testing.assert_array_equal(state[1],after[1]);self.assertEqual(state[2:],after[2:])
        self.assertEqual(list(inspect.signature(qc.replay_mask).parameters),['rgb','trace'])

    def test_tampered_circle_or_mask_hash_blocks_without_repair(self):
        for key in ('circle_mask_sha256','mask_sha256'):
            trace=copy.deepcopy(self.trace);trace[key]='changed'
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                qc.replay_mask(self.rgb,trace)

    def test_changed_rgb_is_rejected(self):
        rgb=self.rgb.copy();rgb[0,0]=255
        with self.assertRaisesRegex(ValueError,'RGB hash changed'):
            qc.replay_mask(rgb,self.trace)

    def test_exact_containment_and_two_pixel_spatial_flag(self):
        fov=np.zeros((256,256),bool);fov[:,:128]=True
        gt=np.zeros(fov.shape,np.uint8);gt[100,[127,128,130]]=255
        before=gt.copy();r=qc.containment(fov,gt)
        self.assertEqual(r['gt_pixels'],3);self.assertEqual(r['outside_pixels'],2)
        self.assertEqual(r['outside_more_than_2px512'],1)
        self.assertAlmostEqual(r['outside_fraction'],2/3)
        self.assertEqual(r['max_outside_distance_px512'],6.)
        np.testing.assert_array_equal(gt,before)

    def test_zero_outside_and_empty_gt_are_finite(self):
        gt=np.zeros(self.mask.shape,np.uint8);gt[128,128]=255
        r=qc.containment(self.mask,gt)
        self.assertEqual(r['outside_pixels'],0)
        self.assertEqual(r['max_outside_distance_px512'],0.)
        r=qc.containment(self.mask,np.zeros_like(gt))
        self.assertEqual(r['outside_fraction'],0.)
        json.dumps(r,allow_nan=False)

    def test_empty_fov_and_invalid_gt_block(self):
        gt=np.zeros(self.mask.shape,np.uint8)
        for fov,bad_gt in ((np.zeros_like(self.mask),gt),(self.mask,gt[:128]),
                           (self.mask,np.ones_like(gt)),(self.mask,gt.astype(float))):
            with self.assertRaises(ValueError):qc.containment(fov,bad_gt)

    def test_native_and_model_nearest_grids_are_reported_separately(self):
        fov=np.zeros((1024,1024),bool);fov[:,:128]=True
        gt=np.zeros(fov.shape,np.uint8);gt[100,[133,134]]=255
        r=qc.both_grids(fov,gt)
        self.assertEqual(r['native']['outside_pixels'],2)
        self.assertEqual(r['native']['outside_more_than_2px512'],2)
        self.assertEqual(r['model512']['outside_pixels'],1)
        self.assertEqual(r['model512']['outside_more_than_2px512'],1)

    def test_opaque_rgba_is_safe_nonopaque_alpha_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mask.png'
            gt=np.zeros((64,64),np.uint8);gt[20:40,30:32]=255
            rgba=np.dstack((gt,gt,gt,np.full_like(gt,255)))
            Image.fromarray(rgba).save(path)
            decoded,info=qc.read_gt(path,qc.file_sha256(path),gt.shape)
            np.testing.assert_array_equal(decoded,gt)
            self.assertEqual(info['alpha_min'],255);self.assertEqual(info['mode'],'RGBA')
            rgba[0,0,3]=0;Image.fromarray(rgba).save(path)
            with self.assertRaisesRegex(ValueError,'Nonopaque'):
                qc.read_gt(path,qc.file_sha256(path),gt.shape)

    def test_gt_hash_and_alignment_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mask.png';Image.fromarray(np.zeros((64,64),np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError,'hash changed'):
                qc.read_gt(path,'changed',(64,64))
            with self.assertRaisesRegex(ValueError,'aligned'):
                qc.read_gt(path,qc.file_sha256(path),(32,32))

    def test_failed_replay_stops_before_gt_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'image.png';cv2.imwrite(str(image),cv2.cvtColor(self.rgb,cv2.COLOR_RGB2BGR))
            out=root/'qc';out.mkdir()
            row=dict(file='synthetic.png',image_sha256=qc.file_sha256(image),mask_sha256='not read')
            trace=copy.deepcopy(self.trace);trace['mask_sha256']='changed'
            with patch.object(qc,'load_partition',return_value=[row]), \
                 patch.object(qc,'load_reference',return_value=([dict(fov_trace=trace)],{})), \
                 patch.object(qc,'claim_output',return_value=out), \
                 patch.object(qc,'source_path',return_value=image), \
                 patch.object(qc,'gt_path',return_value=root/'not_read.png'), \
                 patch.object(qc,'read_gt') as gt_read:
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    qc.run(out)
                gt_read.assert_not_called()


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    print('OFFLINE GT QC SAFETY CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Synthetic arrays/temp masks only; no FIVES, saved QC, checkpoints or model performance.')
    sys.exit(0 if result.wasSuccessful() else 1)

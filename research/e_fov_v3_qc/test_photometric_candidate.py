"""Tiny synthetic checks for the FOV-only change; no FIVES or saved QC access."""
import inspect
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import candidate
import photometric_candidate as p
from test_candidate import disk

sys.path.insert(0,str(candidate.ROOT/'benchmark'))
from datasets import degrade_v2 as original


class PhotometricChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb,_=disk(True)
        cls.fov=p._new_fov(cls.rgb)

    def run_new(self,seed=23,**kwargs):
        with patch.object(p,'_new_fov',return_value=self.fov):
            return p.augment_candidate(self.rgb,generator=torch.Generator().manual_seed(seed),
                                       qc_preview=True,**kwargs)

    def test_preview_is_mandatory_and_gt_is_not_an_argument(self):
        with self.assertRaisesRegex(ValueError,'QC_ONLY'):
            p.augment_candidate(self.rgb,generator=torch.Generator().manual_seed(23))
        self.assertNotIn('gt',inspect.signature(p.augment_candidate).parameters)
        self.assertNotIn('mask',inspect.signature(p.augment_candidate).parameters)

    def test_private_namespace_does_not_patch_original(self):
        estimator=original.estimate_fov
        self.run_new(stress='contrast')
        self.assertIs(original.estimate_fov,estimator)
        private=p.load_photometry();self.assertIsNot(private,original)
        self.assertEqual(private.RECIPE,original.RECIPE)

    def test_gate_selection_parameters_and_rng_match_original(self):
        for seed in (23,42,7,0,1,2,3,4):
            _,old=original.augment_v2(self.rgb,generator=torch.Generator().manual_seed(seed),diagnostic_preview=True)
            _,new=self.run_new(seed)
            self.assertEqual(p.sampled_trace(old),p.sampled_trace(new))
            self.assertLessEqual(len(new['operations']),2)
            self.assertNotEqual(set(new['applied_order']),{'blur','noise'})

    def test_stress_policy_and_outside_pixels_unchanged(self):
        before=self.rgb.copy();mask=self.fov[0]
        for stress in (*original.ORDER,'combined'):
            _,old=original.augment_v2(self.rgb,generator=torch.Generator().manual_seed(23),
                                      stress=stress,diagnostic_preview=True)
            result,new=self.run_new(stress=stress)
            self.assertEqual(p.sampled_trace(old),p.sampled_trace(new))
            self.assertTrue(np.array_equal(result[~mask],self.rgb[~mask]))
            self.assertTrue(np.array_equal(self.rgb,before));self.assertFalse(new['training_approved'])

    def test_closed_gate_is_pixel_identical(self):
        result,trace=self.run_new(gate_override=False)
        self.assertFalse(trace['active']);self.assertTrue(np.array_equal(result,self.rgb))

    def test_same_fov_gives_exact_original_photometric_pixels(self):
        fov=original.estimate_fov(self.rgb)
        with patch.object(p,'_new_fov',return_value=fov):
            for stress in (*original.ORDER,'combined'):
                old,_=original.augment_v2(self.rgb,generator=torch.Generator().manual_seed(7),stress=stress,diagnostic_preview=True)
                new,_=p.augment_candidate(self.rgb,generator=torch.Generator().manual_seed(7),stress=stress,qc_preview=True)
                self.assertTrue(np.array_equal(old,new))

    def test_global_rng_and_unrelated_sampler_rng_are_untouched(self):
        sampler=torch.Generator().manual_seed(55);sample_before=sampler.get_state().clone()
        py=random.getstate();np_before=np.random.get_state();global_before=torch.get_rng_state().clone()
        self.run_new(stress='noise')
        self.assertEqual(random.getstate(),py);self.assertTrue(torch.equal(global_before,torch.get_rng_state()))
        np_after=np.random.get_state();self.assertEqual(np_before[0],np_after[0])
        self.assertTrue(np.array_equal(np_before[1],np_after[1]));self.assertEqual(np_before[2:],np_after[2:])
        self.assertTrue(torch.equal(sample_before,sampler.get_state()))

    def test_source_tampering_is_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'changed.py';path.write_text('raise RuntimeError("must not execute")')
            with patch.object(p,'SOURCE',path):
                with self.assertRaisesRegex(ValueError,'source changed'):p.load_photometry()

    def test_empty_fov_blocks_even_a_closed_gate(self):
        with self.assertRaisesRegex(ValueError,'FOV_BLOCKED'):
            p.augment_candidate(np.zeros_like(self.rgb),generator=torch.Generator().manual_seed(23),
                                gate_override=False,qc_preview=True)


if __name__=='__main__':unittest.main(verbosity=2)

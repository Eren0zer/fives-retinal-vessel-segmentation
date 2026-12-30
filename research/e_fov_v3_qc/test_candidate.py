"""Small synthetic arrays only; no FIVES/QC/checkpoint access."""
import inspect
import random
import unittest

import cv2
import numpy as np
import torch

import candidate as c


def disk(dark=False):
    y, x = np.ogrid[:512, :512]
    support = (x-255.5)**2 + (y-255.5)**2 <= 250.**2
    rgb = np.zeros((512, 512, 3), np.uint8)
    rgb[support] = (100, 50, 30)
    if dark:
        rgb[support & (np.broadcast_to(x, support.shape) >= 256)] = (8, 1, 0)
    return rgb, support


class EGridChecks(unittest.TestCase):
    def test_dark_retina_and_input_integrity(self):
        rgb, support = disk(True); before = rgb.copy()
        mask, _, trace = c.estimate_candidate(rgb)
        c.require_screened(trace)
        self.assertTrue(mask[256, 400])
        self.assertGreater((mask & support).sum()/support.sum(), .97)
        self.assertTrue(np.array_equal(rgb, before))

    def test_empty_and_full_canvas_block_without_fallback(self):
        for value in (0, 2, 255):
            with self.subTest(value=value):
                _, _, trace = c.estimate_candidate(np.full((512, 512, 3), value, np.uint8))
                self.assertFalse(trace['screening_pass'])
                self.assertFalse(trace['fallback_used'])
                with self.assertRaisesRegex(ValueError, 'FOV_BLOCKED'):c.require_screened(trace)

    def test_original_eight_pixel_transition(self):
        rgb, _ = disk(); mask, alpha, _ = c.estimate_candidate(rgb)
        distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2,
                                         cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        t = np.clip(distance/8., 0., 1.)
        self.assertTrue(np.array_equal(alpha, (t*t*(3.-2.*t)).astype(np.float32)))
        self.assertTrue(np.all(alpha[~mask] == 0))
        self.assertTrue(np.all(alpha[distance >= 8] == 1))
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))

    def test_deterministic_and_global_rng_untouched(self):
        rgb, _ = disk(); py = random.getstate(); np_before = np.random.get_state()
        torch_before = torch.get_rng_state().clone()
        a = c.estimate_candidate(rgb); b = c.estimate_candidate(rgb)
        self.assertTrue(np.array_equal(a[0], b[0]));self.assertEqual(a[2], b[2])
        self.assertEqual(random.getstate(), py)
        np_after = np.random.get_state()
        self.assertEqual(np_before[0], np_after[0]);self.assertTrue(np.array_equal(np_before[1], np_after[1]))
        self.assertEqual(np_before[2:], np_after[2:]);self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))

    def test_gt_and_quality_are_not_detector_arguments(self):
        self.assertEqual(list(inspect.signature(c.estimate_candidate).parameters), ['rgb'])

    def test_screening_pass_does_not_authorize_training(self):
        _, _, trace = c.estimate_candidate(disk()[0]);c.require_screened(trace)
        self.assertFalse(trace['valid_for_training']);self.assertFalse(trace['training_approved'])
        with self.assertRaisesRegex(ValueError, 'QC_ONLY'):c.require_training_release(trace)

    def test_wrong_model_grid_or_dtype_rejected(self):
        for image in (np.zeros((256, 256, 3), np.uint8), np.zeros((512, 512, 3), np.float32)):
            with self.assertRaises(ValueError):c.estimate_candidate(image)


if __name__ == '__main__':
    unittest.main(verbosity=2)

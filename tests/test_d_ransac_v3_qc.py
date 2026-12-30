"""Small synthetic checks only. Does not read FIVES data or saved QC/checkpoints."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmark'))
import fov_ransac_candidate_v3 as candidate
from datasets.preprocessing import fov_mask, illum_gamma
from ed_qc_common import begin_output
from prepare_d_ransac_v3_visual_qc import gt_diagnostics, validate_rois


def disk(*, dark_half=False, center=(127.5, 127.5), radius=125.0):
    yy, xx = np.ogrid[:256, :256]
    truth = (xx-center[0])**2 + (yy-center[1])**2 <= radius**2
    rgb = np.zeros((256, 256, 3), np.uint8)
    rgb[truth] = (100, 50, 30)
    if dark_half:
        rgb[truth & (np.broadcast_to(xx, truth.shape) >= 128)] = (8, 1, 0)
    return rgb, truth


class FOVChecks(unittest.TestCase):
    def test_circle_geometry_and_native_alignment(self):
        rgb, truth = disk()
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertEqual(mask.shape, truth.shape)
        self.assertEqual(mask.dtype, bool)
        self.assertGreater((mask & truth).sum()/(mask | truth).sum(), .97)
        self.assertLess(abs(trace['center_xy_native'][0]-127.5), 1)

    def test_dark_retina_supported_by_original_rgb_is_retained(self):
        rgb, truth = disk(dark_half=True)
        old = fov_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 15)
        self.assertFalse(old[128, 200])
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertTrue(mask[128, 200])
        self.assertGreater((mask & truth).sum()/truth.sum(), .97)

    def test_detached_bright_label_does_not_set_the_boundary(self):
        rgb, _ = disk()
        rgb[:6, :6] = 255
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertGreaterEqual(trace['external_components'], 2)
        self.assertFalse(mask[2, 2])

    def test_black_full_canvas_and_below_threshold_block(self):
        for value in (0, 2, 255):
            with self.subTest(value=value):
                mask, trace = candidate.detect_fov(np.full((256, 256, 3), value, np.uint8))
                self.assertFalse(trace['geometry_pass'])
                self.assertFalse(trace['fallback_used'])
                with self.assertRaisesRegex(ValueError, 'FOV_BLOCKED'):
                    candidate.require_geometry(trace)

    def test_small_or_off_center_circle_blocks(self):
        for kwargs in (dict(radius=50), dict(center=(90, 128), radius=75)):
            rgb, _ = disk(**kwargs)
            _, trace = candidate.detect_fov(rgb)
            self.assertFalse(trace['geometry_pass'])
            self.assertIn('FOV_AREA_OUT_OF_RANGE', trace['failures'])

    def test_ellipse_and_missing_half_have_no_silent_circle_approval(self):
        ellipse = np.zeros((256, 256, 3), np.uint8)
        cv2.ellipse(ellipse, (128, 128), (125, 115), 0, 0, 360, (100, 50, 30), -1)
        half, _ = disk()
        half[:, 128:] = 0
        for rgb in (ellipse, half):
            _, trace = candidate.detect_fov(rgb)
            self.assertFalse(trace['geometry_pass'], trace)
            self.assertFalse(trace['fallback_used'])

    def test_invalid_inputs_rejected(self):
        for rgb in (None, np.zeros((64, 65, 3), np.uint8), np.zeros((32, 32, 3), np.uint8),
                    np.zeros((64, 64), np.uint8), np.zeros((64, 64, 3), np.float32)):
            with self.assertRaises(ValueError):
                candidate.detect_fov(rgb)

    def test_repeatable_trace_and_global_numpy_rng_untouched(self):
        rgb, _ = disk(dark_half=True)
        state = np.random.get_state()
        first, ta = candidate.detect_fov(rgb)
        second, tb = candidate.detect_fov(rgb)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(ta, tb)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        json.dumps(ta, allow_nan=False)

    def test_geometry_pass_does_not_approve_training_or_take_gt(self):
        rgb, _ = disk()
        _, trace = candidate.detect_fov(rgb)
        self.assertFalse(trace['approved_for_training'])
        self.assertEqual(trace['status'], 'GEOMETRY_PASS_REVIEW_REQUIRED')
        self.assertEqual(list(inspect.signature(candidate.detect_fov).parameters), ['rgb'])
        self.assertEqual(list(inspect.signature(candidate.d_candidate).parameters), ['bgr'])

    def test_failed_geometry_blocks_illumination_before_call(self):
        with patch.object(candidate, 'illum_with_fov') as transform:
            with self.assertRaisesRegex(ValueError, 'FOV_BLOCKED'):
                candidate.d_candidate(np.zeros((256, 256, 3), np.uint8))
            transform.assert_not_called()


class DChecks(unittest.TestCase):
    def test_same_fov_gives_exact_historical_d_arithmetic(self):
        rgb, _ = disk()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        fov = fov_mask(bgr, 15)
        expected = illum_gamma(bgr, SimpleNamespace(**candidate.D_SPEC))
        actual = candidate.illum_with_fov(bgr, fov)
        np.testing.assert_array_equal(actual, expected)

    def test_source_unchanged_and_output_zero_only_outside_candidate_mask(self):
        rgb, _ = disk(dark_half=True)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        before = bgr.copy()
        out, fov, trace = candidate.d_candidate(bgr)
        np.testing.assert_array_equal(bgr, before)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, bgr.shape)
        self.assertTrue(np.all(out[~fov] == 0))
        self.assertGreater(int(out[128, 200].max()), 0)
        self.assertFalse(trace['approved_for_training'])

    def test_empty_or_changed_illumination_parameters_rejected(self):
        rgb, truth = disk()
        for fov in (np.zeros_like(truth), truth.astype(np.uint8), truth[:128]):
            with self.assertRaises(ValueError):
                candidate.illum_with_fov(rgb, fov)
        for key, value in (('gamma', .9), ('sigma', 30.), ('bg_size', 256), ('fov_thresh', 2)):
            parameters = dict(candidate.D_SPEC, **{key: value})
            with self.assertRaisesRegex(ValueError, 'parameters changed'):
                candidate.illum_with_fov(rgb, truth, parameters)

    def test_gt_is_unchanged_and_offline_diagnostics_detect_interior_loss(self):
        rgb, truth = disk(dark_half=True)
        gt = np.zeros(truth.shape, np.uint8)
        gt[128, 180:210] = 255
        before = gt.copy()
        old = fov_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 15)
        fov, _ = candidate.detect_fov(rgb)
        self.assertEqual(gt_diagnostics(old, gt)['gt_outside_fov_fraction'], 1.)
        self.assertGreater(gt_diagnostics(old, gt)['gt_more_than_2px512_outside'], 0)
        self.assertEqual(gt_diagnostics(fov, gt)['gt_outside_fov_pixels'], 0)
        np.testing.assert_array_equal(gt, before)

    def test_saved_roi_mapping_and_no_output_overwrite(self):
        native = {k: [48, 64, 48, 48] for k in ('fine', 'dark', 'edge')}
        scaled = {k: [96, 128, 96, 96] for k in native}
        validate_rois(dict(roi_xywh_native=native, roi_xywh_512=scaled), (256, 256))
        with tempfile.TemporaryDirectory(prefix='D_RANSAC_synthetic_') as tmp:
            root = Path(tmp) / 'qc'
            out = begin_output(root / 'new', root)
            marker = (out / 'INCOMPLETE.txt').read_bytes()
            with self.assertRaises(ValueError):
                begin_output(out, root)
            self.assertEqual((out / 'INCOMPLETE.txt').read_bytes(), marker)
            with self.assertRaises(ValueError):
                begin_output(root.parent / 'runs/A_raw/seed23', root)
            self.assertFalse((root.parent / 'runs').exists())


class BackgroundRegressionChecks(unittest.TestCase):
    def test_colored_nonzero_background_and_dark_half(self):
        rgb, truth = disk(dark_half=True)
        offset = np.array([3, 1, 4], dtype=np.uint8)
        rgb = rgb + offset
        original = rgb.copy()
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertEqual(trace['background_rgb'], offset.tolist())
        self.assertTrue(mask[128, 200])
        self.assertFalse(mask[5, 5])
        self.assertGreater((mask & truth).sum()/(mask | truth).sum(), .97)
        np.testing.assert_array_equal(rgb, original)

    def test_corner_label_does_not_set_background(self):
        rgb, _ = disk(dark_half=True)
        rgb += np.array([3, 1, 4], dtype=np.uint8)
        rgb[:16, :16] = 250
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertEqual(trace['background_rgb'], [3., 1., 4.])
        self.assertTrue(mask[128, 200])

    def test_background_noise_and_mad_are_recorded(self):
        rgb, truth = disk()
        rng = np.random.default_rng(4001)
        bg = np.clip(8+rng.normal(0, 1, rgb.shape), 0, 255).astype(np.uint8)
        rgb[~truth] = bg[~truth]
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertGreaterEqual(trace['excess_threshold'], 4.)
        self.assertTrue(np.isfinite(trace['background_mad_rgb']).all())
        self.assertGreater((mask & truth).sum()/(mask | truth).sum(), .97)

    def test_constant_nonzero_background_is_blocked(self):
        for color in ([3, 1, 4], [20, 12, 8]):
            rgb = np.empty((256, 256, 3), np.uint8)
            rgb[:] = color
            mask, trace = candidate.detect_fov(rgb)
            self.assertFalse(mask.any())
            self.assertEqual(trace['failures'], ['EMPTY_RGB_SUPPORT'])

    def test_native_pixel_mapping_on_downsampled_input(self):
        yy, xx = np.ogrid[:1024, :1024]
        truth = (xx-511.5)**2+(yy-511.5)**2 <= 500**2
        rgb = np.full((1024, 1024, 3), (3, 1, 4), np.uint8)
        rgb[truth] = (90, 40, 20)
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertLess(abs(trace['center_xy_native'][0]-511.5), 1)
        self.assertGreater((mask & truth).sum()/(mask | truth).sum(), .985)

    def test_empty_fov_diagnostics_have_no_overflow_or_fake_distance(self):
        fov = np.zeros((256, 256), bool)
        gt = np.zeros(fov.shape, np.uint8)
        gt[128, 100:120] = 255
        with np.errstate(over='raise', invalid='raise'):
            record = gt_diagnostics(fov, gt)
        self.assertEqual(record['distance_status'], 'undefined_empty_fov')
        self.assertIsNone(record['gt_more_than_2px512_outside'])
        self.assertEqual(record['gt_outside_fov_pixels'], 20)
        json.dumps(record, allow_nan=False)

    def test_original_geometry_screening_thresholds_unchanged(self):
        import fov_ransac_candidate as v1
        for key in ('area_min', 'area_max', 'residual_px512', 'center_offset_max',
                    'min_inlier_fraction', 'min_supported_sectors', 'min_points_per_sector'):
            self.assertEqual(candidate.SPEC[key], v1.SPEC[key], key)


class ExteriorCompletionChecks(unittest.TestCase):
    def test_inward_dark_sector_is_not_used_as_outer_boundary(self):
        rgb, truth = disk()
        yy, xx = np.ogrid[:256, :256]
        angle = np.arctan2(yy-127.5, xx-127.5)
        radius = np.sqrt((xx-127.5)**2+(yy-127.5)**2)
        rgb[(np.abs(angle) < np.pi/7) & (radius > 55)] = 0
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertTrue(mask[128, 220])
        self.assertGreater(trace['raw_boundary_p90_px512'], 2)
        self.assertLessEqual(trace['boundary_residual_p90_px512'], 2)
        self.assertEqual(trace['boundary_validation_definition'],
                         'all observed hull vertices; NOT filtered RANSAC inliers')
        self.assertGreater((mask & truth).sum()/truth.sum(), .97)

    def test_observed_protrusion_is_not_cut_by_circle(self):
        rgb, truth = disk(radius=120)
        rgb[120:136, 240:251] = (100, 50, 30)
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertTrue(mask[128, 249])
        self.assertGreater(trace['observed_outside_circle_pixels'], 0)
        self.assertGreaterEqual(trace['fov_fraction'], trace['circle_fraction'])

    def test_native_thin_protrusion_is_preserved_without_resizing_mask(self):
        yy, xx = np.ogrid[:1024, :1024]
        truth = (xx-511.5)**2+(yy-511.5)**2 <= 480**2
        rgb = np.zeros((1024, 1024, 3), np.uint8)
        rgb[truth] = (100, 50, 30)
        rgb[505:519, 985:1002] = (100, 50, 30)
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertTrue(mask[512, 999])
        self.assertGreater(trace['observed_outside_circle_pixels'], 0)

    def test_separate_label_is_not_added_by_union(self):
        rgb, _ = disk()
        rgb[:12, :12] = 255
        mask, trace = candidate.detect_fov(rgb)
        self.assertTrue(trace['geometry_pass'], trace['failures'])
        self.assertFalse(mask[5, 5])
        self.assertGreaterEqual(trace['native_rgb_components'], 2)


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    print('D RANSAC V3 QC SYNTHETIC CHECKS: ' + ('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Synthetic arrays only; no FIVES images, saved QC, checkpoints, training or official-test performance.')
    sys.exit(0 if result.wasSuccessful() else 1)

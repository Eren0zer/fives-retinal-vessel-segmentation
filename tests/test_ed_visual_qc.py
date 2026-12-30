"""Small synthetic CPU checks for E/D QC. No FIVES/checkpoint/test data access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmark'))
import ed_qc_common as qc
from datasets.degrade import degrade
from datasets.preprocessing import fov_mask, illum_gamma


def legacy_degrade(image, p=0.5):
    """Frozen pre-QC implementation for default-output AND RNG-state compatibility."""
    def u(lo, hi):
        return lo + (hi-lo) * torch.rand(1).item()
    if torch.rand(1).item() >= p:
        return image
    out = image.astype(np.float32)
    h, w = out.shape[:2]
    if torch.rand(1).item() < .5:
        out = cv2.GaussianBlur(out, (0, 0), u(1.0, 3.0))
    if torch.rand(1).item() < .5:
        mean = out.mean()
        out = u(.5, .85) * (out-mean) + mean
    if torch.rand(1).item() < .5:
        cy, cx = h*u(.3, .7), w*u(.3, .7)
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((yy-cy)**2 + (xx-cx)**2) / (.5*max(h, w))
        out = out * (1-u(.3, .7)*np.clip(r, 0, 1)**2)[..., None]
    if torch.rand(1).item() < .5:
        out = out * u(.5, 1)
    if torch.rand(1).item() < .5:
        out = out + torch.randn(out.shape).numpy() * u(2, 8)
    return np.clip(out, 0, 255).astype(np.uint8)


class EChecks(unittest.TestCase):
    def setUp(self):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)
        self.rgb = (np.arange(32*32*3).reshape(32, 32, 3) % 256).astype(np.uint8)
        self.mask = np.zeros((32, 32), np.uint8)
        self.mask[4:28, 15:17] = 255

    def test_default_matches_original_output_and_rng_state(self):
        for seed in range(32):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                expected = legacy_degrade(self.rgb)
                expected_state = torch.get_rng_state().clone()
                torch.manual_seed(seed)
                actual = degrade(self.rgb)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_state))

    def test_explicit_generator_matches_original_and_leaves_global_rng(self):
        for seed in (0, 7, 23, 42):
            torch.manual_seed(seed)
            expected = legacy_degrade(self.rgb)
            state = torch.get_rng_state().clone()
            actual = degrade(self.rgb, generator=qc.generator(seed))
            np.testing.assert_array_equal(expected, actual)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_trace_does_not_change_draws_or_pixels(self):
        for seed in (0, 7, 23, 42):
            first, second, trace = qc.generator(seed), qc.generator(seed), {}
            a = degrade(self.rgb, generator=first)
            b = degrade(self.rgb, generator=second, trace=trace)
            np.testing.assert_array_equal(a, b)
            self.assertTrue(torch.equal(first.get_state(), second.get_state()))
            json.dumps(trace, allow_nan=False)

    def test_mask_and_inputs_preserved_across_all_variant_types(self):
        raw, mask = self.rgb.copy(), self.mask.copy()
        for kind in ('random', *qc.STRESS):
            result, returned_mask, trace = qc.photo_pair(self.rgb, self.mask, seed=23, kind=kind)
            self.assertEqual(result.shape, self.rgb.shape)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(returned_mask, mask)
            np.testing.assert_array_equal(self.mask, mask)
            np.testing.assert_array_equal(self.rgb, raw)
            self.assertTrue(trace['mask_unchanged'])

    def test_gate_closed_is_true_noop(self):
        trace = {}
        actual = degrade(self.rgb, p=0, generator=qc.generator(23), trace=trace)
        np.testing.assert_array_equal(actual, self.rgb)
        self.assertFalse(trace['active'])
        self.assertEqual(trace['operations'], {})

    def test_parameter_ranges_and_trace_branch_coverage(self):
        seen = set()
        for seed in range(32):
            trace = {}
            degrade(self.rgb, generator=qc.generator(seed), trace=trace)
            for name, op in trace['operations'].items():
                if not op['active']:
                    continue
                seen.add(name)
                if name in ('blur', 'noise'):
                    lo, hi = (1, 3) if name == 'blur' else (2, 8)
                    self.assertTrue(lo <= op['sigma'] <= hi)
                elif name == 'contrast':
                    self.assertTrue(.5 <= op['alpha'] <= .85)
                elif name == 'brightness':
                    self.assertTrue(.5 <= op['factor'] <= 1)
                else:
                    self.assertTrue(.3 <= op['strength'] <= .7)
                    self.assertTrue(.3*32 <= op['center_x'] <= .7*32)
                    self.assertTrue(.3*32 <= op['center_y'] <= .7*32)
        self.assertEqual(seen, set(qc.STRESS[:-1]))

    def test_random_and_stress_are_reproducible(self):
        for kind in ('random', *qc.STRESS):
            a, _, ta = qc.photo_pair(self.rgb, self.mask, seed=123, kind=kind)
            b, _, tb = qc.photo_pair(self.rgb, self.mask, seed=123, kind=kind)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(ta, tb)

    def test_stress_endpoints_and_no_fov_mask_added(self):
        constant = np.full((32, 32, 3), 100, np.uint8)
        darkened, _ = qc.stress_variant(constant, 'brightness', 23)
        self.assertTrue(np.all(darkened == 50))
        black = np.zeros_like(constant)
        noisy, _ = qc.stress_variant(black, 'noise', 23)
        self.assertGreater(np.count_nonzero(noisy), 0)  # Candidate allows outside-FOV noise.
        image = black.copy()
        image[8:24, 8:24] = 200
        contrast, _ = qc.stress_variant(image, 'contrast', 23)
        self.assertGreater(int(contrast[0, 0, 0]), 0)  # Deliberately expose background lift.

    def test_sampler_sequence_independent_of_augmentation_draws(self):
        # Synthetic weights only. This does not implement/approve the future training sampler.
        weights = torch.tensor([1., 3., 2., 6.], dtype=torch.double)
        def draw(with_aug):
            sampler_rng, augmentation_rng = qc.generator(24), qc.generator(9001)
            sampler = WeightedRandomSampler(weights, 24, replacement=True, generator=sampler_rng)
            sequence = []
            for index in sampler:
                sequence.append(index)
                if with_aug:
                    degrade(self.rgb, generator=augmentation_rng)
            return sequence, sampler_rng.get_state()
        a, state_a = draw(False)
        b, state_b = draw(True)
        self.assertEqual(a, b)
        self.assertTrue(torch.equal(state_a, state_b))

    def test_mask_shared_geometry_alignment_synthetic_marker(self):
        # Exercise the existing FIVES geometry with a marker that equals its mask.
        from datasets.fives import FIVES
        from munch import Munch
        bgr = np.repeat(self.mask[..., None], 3, axis=2)
        dataset = FIVES(Munch(clahe=False, size=32, quality_aug=False), ['synthetic'], ['mask'])
        for seed in range(8):
            torch.manual_seed(seed)
            with patch('datasets.fives.cv2.imread', side_effect=[bgr.copy(), self.mask.copy()]):
                image, mask = dataset[0]
            self.assertTrue(torch.equal(image[0], mask[0]))

    def test_exact_plan_count_seed_rule_and_sentinel_coverage(self):
        rows = [{'file': f} for f in qc.EXPECTED]
        plan = qc.variant_plan(rows)
        self.assertEqual(len(plan), 72)
        self.assertEqual(sum(k == 'random' for _, _, k in plan), 48)
        self.assertEqual({r['file'] for r, _, k in plan if k != 'random'}, set(qc.SENTINELS))
        for name in qc.SENTINELS:
            self.assertEqual(sum(r['file'] == name and k != 'random' for r, _, k in plan), 6)
        self.assertEqual(len({(r['file'], v) for r, v, _ in plan}), 72)
        import hashlib
        self.assertEqual(qc.seed_for('56_A.png', 'random_1'),
                         int(hashlib.sha256(b'E_QC_v1|56_A.png|random_1').hexdigest()[:8], 16))


class DChecks(unittest.TestCase):
    def setUp(self):
        self.cases = {name: (bgr, mask) for name, bgr, mask in qc.synthetic_fov_cases()}

    def test_empty_and_threshold15_block_transform(self):
        for name in ('black', 'threshold15'):
            bgr, _ = self.cases[name]
            self.assertFalse(fov_mask(bgr, 15).any())
            with patch.object(qc, 'illum_gamma') as transform:
                with self.assertRaisesRegex(ValueError, 'EMPTY_FOV'):
                    qc.checked_d(bgr)
                transform.assert_not_called()

    def test_threshold16_full_mask_and_original_arithmetic(self):
        bgr, _ = self.cases['threshold16']
        self.assertTrue(fov_mask(bgr, 15).all())
        from types import SimpleNamespace
        np.testing.assert_array_equal(qc.checked_d(bgr), illum_gamma(bgr, SimpleNamespace(**qc.D_SPEC)))

    def test_hole_reported_but_not_filled_in_candidate(self):
        bgr, mask = self.cases['dark_hole']
        fov, guide, stats = qc.fov_diagnostics(bgr, mask)
        self.assertFalse(fov[32, 32])
        self.assertTrue(guide[32, 32])
        self.assertGreater(stats['holes'], 0)
        self.assertGreater(stats['guide_minus_raw_pixels'], 0)
        self.assertTrue(np.all(qc.checked_d(bgr)[32, 32] == 0))

    def test_multiple_components_are_not_removed(self):
        bgr, mask = self.cases['separate_regions']
        fov, _, stats = qc.fov_diagnostics(bgr, mask)
        self.assertEqual(stats['components'], 2)
        self.assertTrue(fov[32, 15] and fov[32, 49])
        self.assertIn('MULTIPLE_FOV_COMPONENTS', stats['warnings'])

    def test_dark_peripheral_vessel_warns_without_changing_gt(self):
        bgr, mask = self.cases['dark_peripheral_vessel']
        before = mask.copy()
        _, _, stats = qc.fov_diagnostics(bgr, mask)
        self.assertGreater(stats['gt_outside_fov_pixels'], 0)
        self.assertTrue(any('GT_OUTSIDE' in w for w in stats['warnings']))
        np.testing.assert_array_equal(mask, before)

    def test_gamma_one_is_identity_on_normalized_intensities(self):
        values = np.array([0., .01, .25, .5, 1.], np.float32)
        np.testing.assert_array_equal(np.power(values, qc.D_SPEC['gamma']), values)
        self.assertEqual(qc.D_SPEC, dict(sigma=60., bg_size=512, gamma=1., fov_thresh=15))

    def test_invalid_input_and_nonfinite_result_rejected(self):
        for bad in (None, np.zeros((3, 3), np.uint8), np.zeros((8, 8, 3), np.float32)):
            with self.assertRaises(ValueError):
                qc.checked_d(bad)
        bgr, _ = self.cases['threshold16']
        with patch.object(qc, 'illum_gamma', return_value=np.full(bgr.shape, np.nan)):
            with self.assertRaisesRegex(ValueError, 'Invalid D output'):
                qc.checked_d(bgr)


class OutputChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='fives_ed_qc_synthetic_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_output_scope_and_no_overwrite(self):
        allowed = self.root / 'qc'
        for target in (allowed, self.root / 'runs/A_raw/seed23', self.root / 'outside'):
            with self.assertRaises(ValueError):
                qc.begin_output(target, allowed)
        out = qc.begin_output(allowed / 'new', allowed)
        marker = (out / 'INCOMPLETE.txt').read_bytes()
        with self.assertRaisesRegex(ValueError, 'Output exists'):
            qc.begin_output(out, allowed)
        self.assertEqual((out / 'INCOMPLETE.txt').read_bytes(), marker)
        self.assertFalse((self.root / 'runs').exists())

    def test_complete_bundle_preserves_blocked_status(self):
        out = qc.begin_output(self.root / 'qc/new', self.root / 'qc')
        qc.finish_output(out, [{'file': 'synthetic.png', 'variant': 'D'}],
                         {'candidate_status': 'BLOCKED_ERROR'}, ['FOV'])
        record = json.loads((out / 'QC_ONLY.json').read_text())
        self.assertEqual(record['candidate_status'], 'BLOCKED_ERROR')
        self.assertEqual(record['generation_status'], 'complete')
        self.assertNotIn('review.csv', record['output_sha256'])
        self.assertFalse((out / 'INCOMPLETE.txt').exists())

    def test_board_and_page_render_smoke_synthetic_only(self):
        out = qc.begin_output(self.root / 'qc/new', self.root / 'qc')
        rgb = np.zeros((32, 32, 3), np.uint8)
        canvas = qc.board([(rgb, 'Synthetic only', 'No FIVES data')], 'QC')
        self.assertEqual(canvas.width, 1584)
        self.assertGreater(canvas.height, 512)
        qc.write_page(out, 'QC <title>', 'Synthetic', [('A < B', 'boards/synthetic.png', 'x & y')])
        text = (out / 'index.html').read_text(encoding='utf-8')
        self.assertIn('A &lt; B', text)
        self.assertIn('x &amp; y', text)

    def test_opaque_rgba_mask_safe_and_nonopaque_mask_rejected(self):
        from PIL import Image
        train = self.root / 'data/FIVES/train'
        for kind in ('Original', 'Ground truth'):
            (train / kind).mkdir(parents=True)
        rgb = np.full((16, 16, 3), 80, np.uint8)
        mask = np.zeros((16, 16), np.uint8)
        mask[3:13, 7:9] = 255
        rgba = np.dstack([mask, mask, mask, np.full_like(mask, 255)])
        image_path, mask_path = train / 'Original/synthetic.png', train / 'Ground truth/synthetic.png'
        Image.fromarray(rgb).save(image_path)
        Image.fromarray(rgba).save(mask_path)
        row = {'file': 'synthetic.png', 'reference_image_sha256': qc.file_sha256(image_path),
               'reference_mask_sha256': qc.file_sha256(mask_path)}
        with patch.object(qc, 'ROOT', self.root):
            _, actual, info = qc.read_pair(row)
            np.testing.assert_array_equal(actual, mask)
            self.assertEqual((info['alpha_min'], info['alpha_max']), (255, 255))
            rgba[0, 0, 3] = 0
            Image.fromarray(rgba).save(mask_path)
            row['reference_mask_sha256'] = qc.file_sha256(mask_path)
            with self.assertRaisesRegex(ValueError, 'Nonopaque mask alpha'):
                qc.read_pair(row)


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print('E/D QC SYNTHETIC CHECKS: PASS')
        print('No FIVES images, checkpoints, training or official-test performance were used.')
    sys.exit(0 if result.wasSuccessful() else 1)

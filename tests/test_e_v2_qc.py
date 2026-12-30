"""Synthetic CPU-only E_v2 checks. No FIVES/V1 artifact/checkpoint reads."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmark'))
from datasets.degrade_v2 import (augment_v2, estimate_fov, restore_rng, rng_record,
                                  FOVError, RANGES, PAIRS, ORDER, RECIPE)
from ed_qc_common import generator, EXPECTED
from prepare_e_v2_visual_qc import plan_v2, validate_rois, verify_v1, v1_gate_summary


def synthetic_v1_records():
    """Metadata fixtures only; never reads the actual V1 outputs."""
    records = []
    for i in range(48):
        opened, changed = i < 25, 2 <= i < 25
        name, variant = (('389_G.png', 'random_2') if i == 0 else
                         ('82_A.png', 'random_1') if i == 1 else (f'synthetic_{i}.png', 'random_1'))
        operations = {name: {'active': changed and name == 'brightness'} for name in ORDER} if opened else {}
        records.append({'file': name, 'variant': variant, 'kind': 'random', 'changed': changed,
                        'trace': {'active': opened, 'gate_draw': .25 if opened else .75,
                                  'gate_probability': .5, 'operations': operations}})
    return records


def synthetic_rgb():
    rgb = np.full((64, 64, 3), (2, 3, 4), np.uint8)
    cv2.circle(rgb, (32, 32), 24, (90, 120, 160), -1)
    cv2.line(rgb, (22, 23), (43, 41), (30, 45, 60), 1)
    return rgb


class V2Checks(unittest.TestCase):
    def setUp(self):
        self.rgb = synthetic_rgb()

    def test_outside_fov_exact_even_for_nonzero_original_background(self):
        mask, _, _ = estimate_fov(self.rgb)
        self.assertTrue(np.any(self.rgb[~mask] != 0))
        for stress in (*ORDER, 'combined'):
            result, trace = augment_v2(self.rgb, generator=generator(23), stress=stress, diagnostic_preview=True)
            np.testing.assert_array_equal(result[~mask], self.rgb[~mask])
            self.assertTrue(trace['outside_FOV_exact'])

    def test_gate_off_exact_noop(self):
        result, trace = augment_v2(self.rgb, generator=generator(23), gate_override=False, diagnostic_preview=True)
        np.testing.assert_array_equal(result, self.rgb)
        self.assertFalse(trace['active'])
        self.assertEqual(trace['applied_order'], [])

    def test_reproducibility_and_global_rng_untouched(self):
        global_state = torch.get_rng_state().clone()
        a, ta = augment_v2(self.rgb, generator=generator(23), diagnostic_preview=True)
        b, tb = augment_v2(self.rgb, generator=generator(23), diagnostic_preview=True)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ta, tb)
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))

    def test_recorded_rng_state_replays_entire_realization(self):
        a, trace = augment_v2(self.rgb, generator=generator(7), gate_override=True, diagnostic_preview=True)
        replay = restore_rng(trace['rng_before'])
        b, repeated = augment_v2(self.rgb, generator=replay, gate_override=True, diagnostic_preview=True)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(trace, repeated)
        damaged = copy.deepcopy(trace['rng_before'])
        damaged['state_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'digest'):
            restore_rng(damaged)

    def test_random_selection_ranges_order_and_prohibited_pair(self):
        for seed in range(64):
            result, trace = augment_v2(self.rgb, generator=generator(seed), gate_override=True, diagnostic_preview=True)
            ops = trace['operations']
            self.assertIn(len(ops), (1, 2))
            names = trace['applied_order']
            self.assertFalse('blur' in names and 'noise' in names)
            self.assertEqual(names, [n for n in ORDER if n in names])
            family = 'single' if len(ops) == 1 else 'pair'
            for op in ops:
                lo, hi = RANGES[family][op['name']]
                self.assertTrue(lo <= op['value'] <= hi)
            self.assertEqual(result.dtype, np.uint8)
            self.assertEqual(result.shape, self.rgb.shape)

    def test_recipe_probabilities_and_pair_space_fixed(self):
        self.assertEqual(RECIPE['application_probability'], .5)
        self.assertEqual(RECIPE['single_probability_given_active'], .8)
        self.assertEqual(len(PAIRS), 9)
        self.assertEqual(len(set(PAIRS)), 9)
        self.assertNotIn(('blur', 'noise'), PAIRS)
        self.assertEqual(RANGES['single']['blur'], (.3, .8))
        self.assertEqual(RANGES['pair']['noise'], (1., 1.5))

    def test_stress_is_explicit_and_combined_is_legal_two_operation_case(self):
        _, trace = augment_v2(self.rgb, generator=generator(23), stress='combined', diagnostic_preview=True)
        self.assertEqual(trace['applied_order'], ['blur', 'contrast'])
        self.assertEqual([o['value'] for o in trace['operations']], [.5, .95])
        self.assertTrue(trace['selection']['not_training_distribution'])
        self.assertFalse(trace['training_approved'])

    def test_fov_weight_inward_smoothstep_and_outside_zero(self):
        mask, alpha, stats = estimate_fov(self.rgb)
        self.assertTrue(stats['valid'])
        self.assertTrue(np.all(alpha[~mask] == 0))
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))
        self.assertEqual(float(alpha[32, 32]), 1.)
        self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
        # Flat vertical edge fixture isolates the monotone inward transition.
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[8:56, 8:56] = 100
        _, weights, _ = estimate_fov(rgb)
        self.assertTrue(np.all(np.diff(weights[32, 8:20]) >= 0))
        self.assertEqual(float(weights[32, 15]), 1.)

    def test_fov_uses_rgb_only_and_inputs_not_mutated(self):
        import inspect
        self.assertEqual(list(inspect.signature(estimate_fov).parameters), ['rgb'])
        raw = self.rgb.copy()
        augment_v2(self.rgb, generator=generator(23), gate_override=True, diagnostic_preview=True)
        np.testing.assert_array_equal(self.rgb, raw)

    def test_global_generator_rejected_without_consuming_it(self):
        before = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, 'independent CPU'):
            augment_v2(self.rgb, generator=torch.default_generator)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_empty_invalid_and_suspect_fov_never_silently_rescued(self):
        for rgb in (np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 15, np.uint8)):
            for preview in (False, True):
                with self.assertRaises(FOVError):
                    augment_v2(rgb, generator=generator(23), diagnostic_preview=preview)
        for rgb in (None, np.zeros((4, 4, 3), np.uint8), self.rgb.astype(np.float32)):
            with self.assertRaises(FOVError):
                estimate_fov(rgb)
        suspect = np.full((64, 64, 3), 100, np.uint8)
        with self.assertRaisesRegex(FOVError, 'SUSPECT_FOV'):
            augment_v2(suspect, generator=generator(23))
        _, trace = augment_v2(suspect, generator=generator(23), diagnostic_preview=True)
        self.assertTrue(trace['fov']['warnings'])
        self.assertFalse(trace['training_approved'])

    def test_dark_hole_is_filled_but_explicitly_flagged(self):
        rgb = self.rgb.copy()
        cv2.circle(rgb, (32, 32), 6, (0, 0, 0), -1)
        mask, _, stats = estimate_fov(rgb)
        self.assertTrue(mask[32, 32])
        self.assertGreater(stats['filled_pixels'], 0)
        self.assertTrue(any('FILLED_DARK' in w for w in stats['warnings']))

    def test_sampler_draw_order_independent_of_v2_consumption(self):
        def draws(augment):
            rng, aug_rng = generator(24), generator(700)
            sampler = WeightedRandomSampler(torch.tensor([1., 3., 2., 6.]), 24,
                                             replacement=True, generator=rng)
            result = []
            for index in sampler:
                result.append(index)
                if augment:
                    augment_v2(self.rgb, generator=aug_rng, diagnostic_preview=True)
            return result, rng_record(rng)
        self.assertEqual(draws(False), draws(True))

    def test_qc_plan_counts_and_independent_group_no_v1_counterpart(self):
        plan = plan_v2([{'file': name} for name in EXPECTED])
        self.assertEqual(len(plan), 88)
        for group, count in (('matched', 48), ('stress', 24), ('independent', 16)):
            self.assertEqual(sum(g == group for _, _, g, _ in plan), count)
        self.assertEqual(len({(r['file'], g, v) for r, v, g, _ in plan}), 88)

    def test_roi_validation_rejects_reselection_or_out_of_bounds(self):
        validate_rois({k: [32, 32, 96, 96] for k in ('fine', 'dark', 'edge')})
        with self.assertRaises(ValueError):
            validate_rois({'fine': [0, 0, 32, 32]})
        with self.assertRaises(ValueError):
            validate_rois({k: [500, 0, 96, 96] for k in ('fine', 'dark', 'edge')})

    def test_incomplete_v1_rejected_before_any_image_read(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix='e_v2_synthetic_') as tmp:
            folder = Path(tmp)
            (folder / 'INCOMPLETE.txt').write_text('synthetic', encoding='utf-8')
            with patch('prepare_e_v2_visual_qc.load_png_rgb') as read:
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    verify_v1(folder, [])
                read.assert_not_called()

    def test_v1_gate_counts_separate_from_pixel_changes(self):
        summary = v1_gate_summary(synthetic_v1_records())
        self.assertEqual((summary['gate_open'], summary['gate_closed']), (25, 23))
        self.assertEqual((summary['images_changed'], summary['images_unchanged']), (23, 25))
        self.assertEqual({(r['file'], r['variant']) for r in summary['gate_open_no_operation']},
                         {('389_G.png', 'random_2'), ('82_A.png', 'random_1')})

    def test_v1_noop_gates_cannot_be_silently_closed_to_match_changed_count(self):
        records = synthetic_v1_records()
        for r in records[:2]:
            r['trace'].update(active=False, gate_draw=.75, operations={})
        with self.assertRaisesRegex(ValueError, '25-open/23-closed'):
            v1_gate_summary(records)

    def test_v1_open_noop_identity_and_gate_draw_mismatch_rejected(self):
        records = synthetic_v1_records()
        records[0]['file'] = 'different_synthetic.png'
        with self.assertRaisesRegex(ValueError, 'no-operation cases'):
            v1_gate_summary(records)
        records = synthetic_v1_records()
        records[0]['trace']['gate_draw'] = .75
        with self.assertRaisesRegex(ValueError, 'gate/draw'):
            v1_gate_summary(records)


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print('E V2 SYNTHETIC CHECKS: PASS')
        print('Synthetic CPU arrays only; no FIVES images, V1 outputs, checkpoints or official-test performance.')
    sys.exit(0 if result.wasSuccessful() else 1)

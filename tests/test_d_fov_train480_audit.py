"""Audit safety/reporting regressions using synthetic arrays/temp metadata only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_d_fov_train480 as audit


def fixture():
    mask = np.zeros((64, 64), bool)
    mask[8:56, 8:56] = True
    trace = dict(geometry_pass=True, raw_boundary_p90_px512=.5, supported_sectors=12,
                 observed_rgb_pixels=int(mask.sum()), failures=[], fov_fraction=float(mask.mean()))
    return mask, trace


class AuditSafetyChecks(unittest.TestCase):
    def test_only_train480_metadata_members_are_returned(self):
        order = [dict(file=f'{i}_N.png', original_index=str(i)) for i in range(600)]
        with patch.object(audit, 'file_sha256', return_value=audit.SPLIT_HASH), \
             patch.object(audit, 'read_rows', return_value=order), \
             patch.object(audit, 'manifest_indices', return_value=(list(range(120,600)),list(range(120)))) as split:
            rows = audit.load_partition()
        self.assertEqual(rows, order[120:])
        self.assertEqual(len(rows), 480)
        self.assertIs(split.call_args.kwargs['verify_content'], False)

    def test_changed_split_is_rejected_before_other_reads(self):
        with patch.object(audit, 'file_sha256', return_value='changed'), \
             patch.object(audit, 'read_rows') as read:
            with self.assertRaisesRegex(ValueError, 'split hash changed'):
                audit.load_partition()
            read.assert_not_called()

    def test_unsafe_image_names_cannot_escape_original_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, 'IMAGE_ROOT', Path(tmp)/'Original'):
            for name in ('../val/example.png', 'nested/file.png', 'nested\\file.png'):
                with self.assertRaises(ValueError):
                    audit.source_path(name)
            self.assertEqual(audit.source_path('1_N.png').name, '1_N.png')

    def test_normal_review_routing_has_no_flags_or_mutation(self):
        fov, trace = fixture()
        before, original = fov.copy(), copy.deepcopy(trace)
        flags, completion = audit.inspection_flags(fov, trace)
        self.assertEqual(flags, [])
        self.assertEqual(completion, 0)
        np.testing.assert_array_equal(fov, before)
        self.assertEqual(trace, original)

    def test_dark_completion_and_weak_raw_boundary_are_explicit_flags(self):
        fov, trace = fixture()
        trace.update(raw_boundary_p90_px512=100., supported_sectors=9,
                     observed_rgb_pixels=int(fov.sum()*.8))
        flags, fraction = audit.inspection_flags(fov, trace)
        self.assertEqual(set(flags), {'RAW_BOUNDARY_INCONSISTENT','PARTIAL_ANGULAR_SUPPORT',
                                     'LARGE_CIRCULAR_COMPLETION'})
        self.assertGreater(fraction, .05)
        self.assertTrue(trace['geometry_pass'])  # Review never silently changes geometry acceptance.

    def test_geometry_failure_and_canvas_contact_cannot_be_silenced(self):
        fov, trace = fixture()
        trace['geometry_pass'] = False
        fov[0, 30] = True
        flags, _ = audit.inspection_flags(fov, trace)
        self.assertIn('GEOMETRY_BLOCKED', flags)
        self.assertIn('FOV_TOUCHES_CANVAS', flags)

    def test_rgb_only_analysis_and_mutating_detector_rejected(self):
        rgb = np.zeros((64,64,3), np.uint8)
        fov, trace = fixture()
        with patch.object(audit, 'detect_fov', return_value=(fov, trace)) as detector:
            _, record = audit.analyze_rgb(rgb)
        detector.assert_called_once_with(rgb)
        self.assertFalse(record['approved_for_training'])
        def mutate(image):
            image[0,0] = 255
            return fov, trace
        with patch.object(audit, 'detect_fov', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'mutated'):
                audit.analyze_rgb(rgb)

    def test_output_scope_and_existing_directory_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'qc'
            out = audit.claim_output(root/'audit', root)
            before = (out/'INCOMPLETE.txt').read_bytes()
            with self.assertRaises(ValueError):
                audit.claim_output(out, root)
            self.assertEqual(before, (out/'INCOMPLETE.txt').read_bytes())
            with self.assertRaises(ValueError):
                audit.claim_output(Path(tmp)/'runs/A_raw/seed23', root)
            self.assertFalse((Path(tmp)/'runs').exists())

    def test_finished_report_preserves_blocked_members_and_never_approves_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'qc'
            out = audit.claim_output(root/'audit', root)
            _, trace = fixture()
            records = [dict(file='1_N.png', fov_trace=trace, inspection_flags=[],completion_fraction=0.,board='boards/1.png'),
                       dict(file='2_N.png',fov_trace=dict(geometry_pass=False,failures=['NO_FIT']),
                            inspection_flags=['GEOMETRY_BLOCKED'],completion_fraction=0.,board='boards/2.png')]
            summary = audit.finish(out, records, {})
            self.assertEqual(summary['n_images'], 2)
            self.assertEqual(summary['geometry_blocked'], 1)
            self.assertFalse(summary['approved_for_training'])
            self.assertEqual(summary['candidate_status'], 'BLOCKED_GEOMETRY')
            self.assertFalse((out/'INCOMPLETE.txt').exists())
            self.assertEqual(len(json.loads((out/'records.json').read_text())), 2)

    def test_detector_must_match_the_reviewed_v3_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            meta=dict(version='D_RANSAC_QC_v3',generation_status='complete',n_source_pairs=16,
                      hard_errors=[],fov_spec=audit.SPEC,
                      extra_source_sha256={str(audit.ROOT/'scripts/fov_ransac_candidate_v3.py'):'original'})
            (folder/'QC_ONLY.json').write_text(json.dumps(meta),encoding='utf-8')
            with patch.object(audit,'QC_REFERENCE',folder),patch.object(audit,'file_sha256',return_value='changed'):
                with self.assertRaisesRegex(ValueError,'differs from the reviewed'):
                    audit.reference_snapshot()


if __name__ == '__main__':
    result=unittest.main(verbosity=2,exit=False).result
    print('TRAIN480 AUDIT SAFETY CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Synthetic arrays/temp metadata only; no FIVES images, GT, checkpoints, training or model scores.')
    sys.exit(0 if result.wasSuccessful() else 1)

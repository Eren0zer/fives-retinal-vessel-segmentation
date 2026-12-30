"""Synthetic audit checks; no FIVES/QC/checkpoints or models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import audit_train480 as a
from test_candidate import disk


class AuditChecks(unittest.TestCase):
    def test_source_resize_is_exact_nearest_and_only_one_rgb_file_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rgb=np.arange(48*48*3,dtype=np.uint8).reshape(48,48,3)
            path=root/'fit.png';self.assertTrue(cv2.imwrite(str(path),rgb))
            row=dict(file='fit.png',image_sha256=a.file_sha256(path))
            real=cv2.imread
            with patch.object(a.cv2,'imread',wraps=real) as read:
                result,info=a.read_source(row,root)
            self.assertEqual(read.call_count,1);self.assertEqual(read.call_args.args[0],str(path))
            self.assertTrue(np.array_equal(result,cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),
                                                           (512,512),interpolation=cv2.INTER_NEAREST)))
            self.assertEqual(info['sha256'],row['image_sha256'])

    def test_changed_file_rejected_before_image_decode(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'fit.png').write_bytes(b'changed')
            with patch.object(a.cv2,'imread') as read:
                with self.assertRaisesRegex(ValueError,'hash changed'):
                    a.read_source(dict(file='fit.png',image_sha256='wrong'),root)
                read.assert_not_called()

    def test_path_escape_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unsafe'):
            a.read_source(dict(file='../outside.png',image_sha256='wrong'))

    def test_priority_flags_do_not_rewrite_or_approve_fov(self):
        rgb,_=disk(True);before=rgb.copy()
        expected_mask,alpha,trace=a.candidate.estimate_candidate(rgb)
        # A dark synthetic half is still visible to RGB support detection.
        # Supply an explicit recorded boundary inconsistency to test routing.
        trace['raw_boundary_p90_px512']=9.
        with patch.object(a.candidate,'estimate_candidate',return_value=(expected_mask,alpha,trace)):
            mask,record=a.analyze(rgb)
        self.assertTrue(np.array_equal(rgb,before));self.assertTrue(mask[256,400])
        self.assertTrue(np.array_equal(mask,expected_mask))
        self.assertFalse(record['approved_for_training']);self.assertFalse(record['GT_read'])
        self.assertTrue(record['priority_review'])
        self.assertIn('RAW_BOUNDARY_INCONSISTENT',record['inspection_flags'])

    def test_empty_geometry_is_recorded_as_blocked_without_fallback(self):
        mask,record=a.analyze(np.zeros((512,512,3),np.uint8))
        self.assertFalse(mask.any());self.assertFalse(record['fov_trace']['screening_pass'])
        self.assertIn('GEOMETRY_BLOCKED',record['inspection_flags'])
        self.assertTrue(record['priority_review']);self.assertFalse(record['fov_trace']['fallback_used'])

    def test_existing_output_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);target=root/'existing';target.mkdir();marker=target/'keep.txt'
            marker.write_text('original')
            with self.assertRaisesRegex(ValueError,'exists'):a.claim_output(target,allowed=root)
            self.assertEqual(marker.read_text(),'original')

    def test_diagnostic_records_are_json_serializable(self):
        _,record=a.analyze(disk()[0])
        self.assertEqual(json.loads(json.dumps(record,allow_nan=False)),record)


if __name__=='__main__':unittest.main(verbosity=2)

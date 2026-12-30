"""Small synthetic CPU tests; no real FIVES/ROI/checkpoint reads."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_c_visual_qc import transform_pair, check_config, validate_rois
from ed_qc_common import begin_output


def fixture_config():
    return {'model': {'type': 'Unet', 'args': {}}, 'loss': {'type': 'CE_DiceLoss', 'args': {}},
        'dataset': {'type': 'FIVES', 'path': '../data/FIVES_green_clahe', 'args': {}},
        'optimizer': {'type': 'Adam', 'args': {'lr': 1e-4, 'weight_decay': 1e-5}},
        'lr_scheduler': {'type': 'CosineAnnealingLR', 'args': {'T_max': 70}},
        'size': 512, 'batch_size': 4, 'epochs': 70, 'random_seed': 55, 'seed': 23,
        'seeds': [23, 42, 7], 'num_workers': 2, 'val_per_epochs': 1, 'threshold': .5,
        'amp': True, 'tta': False, 'clahe': False, 'preprocessing_id': 'green_clahe',
        'preprocessing_spec': {'method': 'green_clahe', 'parameters': {'clip': 2., 'tile': 8}},
        'split_manifest': '../data/splits/A_raw_seed23_split55',
        'split_manifest_sha256': 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'}


class CChecks(unittest.TestCase):
    def setUp(self):
        self.bgr = (np.arange(64*64*3).reshape(64, 64, 3) % 256).astype(np.uint8)
        self.mask = np.zeros((64, 64), np.uint8)
        self.mask[8:56, 31:33] = 255

    def test_exact_green_clahe_once_and_identical_channels(self):
        out, _ = transform_pair(self.bgr, self.mask)
        expected = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(self.bgr[..., 1])
        for c in range(3):
            np.testing.assert_array_equal(out[..., c], expected)
        self.assertEqual(out.shape, self.bgr.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_red_blue_changes_do_not_affect_output(self):
        alternative = self.bgr.copy()
        alternative[..., 0], alternative[..., 2] = 0, 255
        a, _ = transform_pair(self.bgr, self.mask)
        b, _ = transform_pair(alternative, self.mask)
        np.testing.assert_array_equal(a, b)

    def test_sources_untouched_deterministic_and_mask_hash_preserved(self):
        original, mask = self.bgr.copy(), self.mask.copy()
        a, record = transform_pair(self.bgr, self.mask)
        b, repeated = transform_pair(self.bgr, self.mask)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(self.bgr, original)
        np.testing.assert_array_equal(self.mask, mask)
        self.assertEqual(record, repeated)
        self.assertEqual(record['GT_before_sha256'], record['GT_after_sha256'])

    def test_invalid_input_or_gt_rejected(self):
        for bgr, mask in ((None, self.mask), (self.bgr.astype(np.float32), self.mask),
                          (self.bgr[..., 0], self.mask), (self.bgr, self.mask[:32]),
                          (self.bgr, np.ones_like(self.mask))):
            with self.assertRaises(ValueError):
                transform_pair(bgr, mask)

    def test_config_rejects_double_clahe_and_e_augmentation(self):
        check_config(fixture_config())
        for key in ('clahe', 'quality_aug', 'quality_weight'):
            cfg = fixture_config()
            cfg[key] = True
            with self.assertRaises(ValueError):
                check_config(cfg)

    def test_config_rejects_protocol_drift(self):
        for key, value in (('seed', 42), ('random_seed', 23), ('epochs', 10), ('size', 256)):
            cfg = fixture_config()
            cfg[key] = value
            with self.assertRaises(ValueError):
                check_config(cfg)

    def test_saved_roi_coordinate_mapping(self):
        native = {key: [256, 384, 384, 384] for key in ('fine', 'edge', 'dark')}
        scaled = {key: [64, 96, 96, 96] for key in native}
        validate_rois(native, scaled, (2048, 2048))
        scaled['fine'] = [65, 96, 96, 96]
        with self.assertRaises(ValueError):
            validate_rois(native, scaled, (2048, 2048))

    def test_output_scope_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(prefix='C_QC_synthetic_') as tmp:
            root = Path(tmp)
            out = begin_output(root / 'qc/new', root / 'qc')
            before = (out / 'INCOMPLETE.txt').read_bytes()
            with self.assertRaises(ValueError):
                begin_output(out, root / 'qc')
            self.assertEqual((out / 'INCOMPLETE.txt').read_bytes(), before)
            with self.assertRaises(ValueError):
                begin_output(root / 'runs/A_raw/seed23', root / 'qc')
            self.assertFalse((root / 'runs').exists())


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    print('C QC SYNTHETIC CHECKS: ' + ('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Synthetic arrays only; no FIVES images, saved QC, model training or official-test performance.')
    sys.exit(0 if result.wasSuccessful() else 1)

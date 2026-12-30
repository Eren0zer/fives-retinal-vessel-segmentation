"""Temporary PNG fixtures only: no FIVES images or performance metrics."""
import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import cv2
import numpy as np
from utils.split_manifest import manifest_indices, file_sha256
from utils.data_provenance import (recipe, recipe_args, json_hash, verify_transformed,
                                   transform_identity, bind_identity)
from datasets.preprocessing import ARMS

sys.path.insert(0, str(ROOT / 'scripts'))
import preprocess


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DataProvenanceChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fives_provenance_synthetic_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'raw'
        self.destination = self.root / 'offline'
        self.manifest = self.root / 'split55'
        self.manifest.mkdir()
        rng = np.random.default_rng(144)
        for split, count in (('train', 10), ('test', 2)):
            for kind in ('Original', 'Ground truth'):
                (self.source / split / kind).mkdir(parents=True)
            for i in range(count):
                name = f'{i:04d}_A.png'
                image = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                mask = (rng.random((32, 32)) > .7).astype(np.uint8) * 255
                self.assertTrue(cv2.imwrite(str(self.source / split / 'Original' / name), image))
                self.assertTrue(cv2.imwrite(str(self.source / split / 'Ground truth' / name), mask))
        self.images = sorted((self.source / 'train/Original').glob('*.png'))
        self.masks = sorted((self.source / 'train/Ground truth').glob('*.png'))
        self.names = [p.name for p in self.images]
        self.rows = [{'file': p.name, 'original_index': i, 'image_sha256': file_sha256(p),
                      'mask_sha256': file_sha256(self.masks[i]),
                      'image_md5': hashlib.md5(p.read_bytes()).hexdigest(),
                      'mask_md5': hashlib.md5(self.masks[i].read_bytes()).hexdigest()}
                     for i, p in enumerate(self.images)]
        indices = list(range(10))
        np.random.RandomState(55).shuffle(indices)
        write_csv(self.manifest / 'dataset_order.csv', self.rows)
        write_csv(self.manifest / 'train.csv', [{'file': self.names[i]} for i in indices[2:]])
        write_csv(self.manifest / 'val.csv', [{'file': self.names[i]} for i in indices[:2]])
        meta = {'schema_version': 1, 'split_seed': 55, 'counts': {'train': 8, 'val': 2},
                'train_duplicate_groups': {'image': [], 'mask': []},
                'files': {name: {'sha256': file_sha256(self.manifest / name)}
                          for name in ('train.csv', 'val.csv', 'dataset_order.csv')}}
        (self.manifest / 'split.json').write_text(json.dumps(meta), encoding='utf-8')
        self.raw_cfg = {'split_manifest': str(self.manifest), 'random_seed': 55, 'clahe': False,
                        'split_manifest_sha256': file_sha256(self.manifest / 'split.json'),
                        'preprocessing_id': 'raw'}
        self.addCleanup(patch.stopall)
        patch('builtins.print').start()

    def create(self, method='lab_clahe', destination=None, limit=0, split='train', spec=None):
        return preprocess.preprocess_dataset(
            self.source, destination or self.destination, split, spec or recipe(method),
            workers=0, limit=limit, expected_count=10 if split == 'train' else 2,
            reference_cfg=self.raw_cfg if split == 'train' else None)

    def cfg(self, method='lab_clahe', spec=None):
        cfg = {key: copy.deepcopy(value) for key, value in self.raw_cfg.items() if key != 'dataset_provenance'}
        cfg.update(preprocessing_id=method, preprocessing_spec=spec or recipe(method))
        return cfg

    def paths(self, root=None, split='train'):
        root = root or self.destination
        return (sorted((root / split / 'Original').glob('*.png')),
                sorted((root / split / 'Ground truth').glob('*.png')))

    def update_meta(self, change):
        path = self.destination / 'train/preprocessing.json'
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_full_preprocessing_binds_manifest_to_training_config(self):
        path = self.create()
        images, masks = self.paths()
        cfg = self.cfg()
        self.assertEqual(manifest_indices(images, masks, cfg), manifest_indices(self.images, self.masks, self.raw_cfg))
        self.assertEqual(cfg['dataset_provenance']['manifest_sha256'], file_sha256(path))
        self.assertEqual(cfg['dataset_provenance']['kind'], 'offline_preprocessing')
        self.assertEqual(cfg['dataset_provenance']['recipe'], recipe('lab_clahe'))

    def test_original_source_bytes_unchanged(self):
        before = {str(p): p.read_bytes() for p in self.images + self.masks}
        self.create()
        self.assertEqual({str(p): p.read_bytes() for p in self.images + self.masks}, before)

    def test_two_worker_preprocessing_on_synthetic_pngs(self):
        path = preprocess.preprocess_dataset(self.source, self.destination, 'train', recipe('lab_clahe'),
                                             workers=2, expected_count=10, reference_cfg=self.raw_cfg)
        self.assertTrue(path.is_file())
        descriptor = verify_transformed(*self.paths(), self.rows, self.cfg())
        self.assertEqual(descriptor['n_images'], 10)

    def test_existing_output_is_not_reused_or_overwritten(self):
        self.create()
        before = {str(p): p.read_bytes() for p in self.destination.rglob('*') if p.is_file()}
        with self.assertRaisesRegex(ValueError, 'Destination split exists'):
            self.create()
        self.assertEqual({str(p): p.read_bytes() for p in self.destination.rglob('*') if p.is_file()}, before)

    def test_legacy_pngs_without_metadata_are_rejected(self):
        self.create()
        (self.destination / 'train/preprocessing.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing or incomplete'):
            verify_transformed(*self.paths(), self.rows, self.cfg())

    def test_preview_is_not_accepted_for_training(self):
        self.create(limit=2)
        with self.assertRaisesRegex(ValueError, 'preview-only'):
            verify_transformed(*self.paths(), self.rows, self.cfg())

    def test_changed_preprocessed_image_rejected(self):
        self.create()
        images, masks = self.paths()
        images[0].write_bytes(b'changed synthetic PNG')
        with self.assertRaisesRegex(ValueError, 'image content changed'):
            verify_transformed(images, masks, self.rows, self.cfg())

    def test_mask_copy_is_independent_and_tampering_rejected(self):
        self.create()
        images, masks = self.paths()
        original = self.masks[0].read_bytes()
        masks[0].write_bytes(b'changed copied mask')
        self.assertEqual(self.masks[0].read_bytes(), original)
        with self.assertRaisesRegex(ValueError, 'mask content changed'):
            verify_transformed(images, masks, self.rows, self.cfg())

    def test_changed_recipe_rejected(self):
        self.create()
        changed = recipe('lab_clahe', clip=3.0)
        self.update_meta(lambda meta: meta.update(recipe=changed, recipe_sha256=json_hash(changed)))
        with self.assertRaisesRegex(ValueError, 'recipe/split mismatch'):
            verify_transformed(*self.paths(), self.rows, self.cfg())

    def test_changed_code_or_dependency_version_rejected(self):
        self.create()
        self.update_meta(lambda meta: meta['transform'].update(opencv='different'))
        with self.assertRaisesRegex(ValueError, 'code or dependency version changed'):
            verify_transformed(*self.paths(), self.rows, self.cfg())

    def test_double_clahe_rejected(self):
        self.create()
        cfg = self.cfg()
        cfg['clahe'] = True
        with self.assertRaisesRegex(ValueError, 'double CLAHE'):
            verify_transformed(*self.paths(), self.rows, cfg)

    def test_wrong_raw_source_reference_rejected(self):
        self.create()
        key = self.names[0]
        self.update_meta(lambda meta: meta['files'][key].update(raw_image_sha256='wrong'))
        with self.assertRaisesRegex(ValueError, 'raw source differs'):
            verify_transformed(*self.paths(), self.rows, self.cfg())

    def test_extra_or_missing_output_rejected(self):
        self.create()
        images, masks = self.paths()
        for requested in ((images[:-1], masks[:-1]), (images + [images[0].with_name('extra.png')], masks)):
            with self.assertRaises(ValueError):
                verify_transformed(*requested, self.rows, self.cfg())

    def test_stale_bound_manifest_rejected_even_if_files_unchanged(self):
        self.create()
        cfg = self.cfg()
        manifest_indices(*self.paths(), cfg)
        original = copy.deepcopy(cfg['dataset_provenance'])
        self.update_meta(lambda meta: meta.update(created_utc='different observation'))
        with self.assertRaisesRegex(ValueError, 'Dataset provenance changed'):
            manifest_indices(*self.paths(), cfg)
        self.assertEqual(cfg['dataset_provenance'], original)

    def test_train_and_test_recipes_must_match(self):
        self.create()
        with self.assertRaisesRegex(ValueError, 'Train/test preprocessing recipe'):
            self.create(method='green_clahe', split='test')
        self.assertFalse((self.destination / 'test').exists())

    def test_matching_test_preprocessing_identity(self):
        self.create()
        self.create(split='test')
        identity = verify_transformed(*self.paths(split='test'), None, self.cfg(), split='test')
        self.assertEqual(identity['split'], 'test')
        self.assertEqual(identity['recipe'], recipe('lab_clahe'))
        self.assertEqual(identity['n_images'], 2)

    def test_failed_job_leaves_incomplete_marker_and_cannot_be_reused(self):
        with patch.object(preprocess, 'process_one', side_effect=OSError('synthetic write failure')):
            with self.assertRaises(OSError):
                self.create()
        self.assertTrue((self.destination / 'train/INCOMPLETE.txt').is_file())
        self.assertFalse((self.destination / 'train/preprocessing.json').exists())
        with self.assertRaisesRegex(ValueError, 'Destination split exists'):
            self.create()

    def test_source_destination_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ancestor overlap'):
            self.create(destination=self.source / 'nested')
        self.assertFalse((self.source / 'nested').exists())

    def test_cli_requires_explicit_split_and_preview_destination(self):
        for argv in (['preprocess', '--arm', 'lab_clahe'],
                     ['preprocess', '--arm', 'lab_clahe', '--split', 'train', '--limit', '5']):
            with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    preprocess.main()
            self.assertEqual(error.exception.code, 2)

    def test_invalid_recipe_values_rejected(self):
        for method, parameters in (('lab_clahe', {'clip': float('nan')}), ('lab_clahe', {'tile': 0}),
                                   ('lab_clahe', {'tile': 1.5}), ('raw', {'clip': 2}),
                                   ('illum_gamma', {'gamma': 0}), ('illum_gamma', {'fov_thresh': 300})):
            with self.assertRaises(ValueError):
                recipe(method, **parameters)

    def test_transforms_match_original_arithmetic(self):
        image = cv2.imread(str(self.images[0]))
        # Independent original expressions for B/C.
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        expected_b = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        green = clahe.apply(image[..., 1])
        expected_c = np.stack([green, green, green], axis=-1)
        self.assertTrue(np.array_equal(ARMS['lab_clahe'](image, recipe_args(recipe('lab_clahe'))), expected_b))
        self.assertTrue(np.array_equal(ARMS['green_clahe'](image, recipe_args(recipe('green_clahe'))), expected_c))
        # Same original D formula, with smaller synthetic background grid for speed.
        spec = recipe('illum_gamma', bg_size=32, sigma=3.0)
        args = recipe_args(spec)
        fov = (cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5) > args.fov_thresh).astype(np.float32)
        small = (args.bg_size, args.bg_size)
        norm = cv2.GaussianBlur(cv2.resize(fov, small, interpolation=cv2.INTER_AREA), (0, 0), args.sigma)
        expected = np.zeros_like(image, dtype=np.float32)
        for channel in range(3):
            ch = image[..., channel].astype(np.float32)
            bg_s = cv2.GaussianBlur(cv2.resize(ch * fov, small, interpolation=cv2.INTER_AREA),
                                    (0, 0), args.sigma) / (norm + 1e-3)
            bg = cv2.resize(bg_s, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
            mean = ch[fov > 0].mean() if fov.any() else 1.0
            expected[..., channel] = ch / (bg + 1.0) * mean
        expected = 255.0 * np.power(np.clip(expected, 0, 255) / 255.0, args.gamma)
        expected = (expected * fov[..., None]).clip(0, 255).astype(np.uint8)
        self.assertTrue(np.array_equal(ARMS['illum_gamma'](image, args), expected))


if __name__ == '__main__':
    unittest.main(verbosity=2)

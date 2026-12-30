"""CPU-only infrastructure checks; no FIVES images or model training are used."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import numpy as np
import torch
from munch import Munch
from utils.split_manifest import file_sha256, manifest_indices
from utils import run_safety as safety
from datasets.utils import fives_loader


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, images, masks):
        self.images_path = images
        self.masks_path = masks
        self.mode = 'train'

    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, index):
        # No file decoding and no model forward pass.
        return torch.tensor(index), torch.tensor(self.mode == 'train')


class InfrastructureChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fives_synthetic_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.object(safety, 'ROOT', self.root).start()
        patch.object(safety, 'PROTECTED', self.root / 'runs/A_raw/seed23').start()
        self.folder = self.root / 'split'
        self.folder.mkdir()
        self.images, self.masks, self.records = [], [], []
        self.names = [f'{i:04d}_A.png' for i in range(10)]
        indices = list(range(10))
        np.random.RandomState(55).shuffle(indices)
        self.tr, self.va = indices[2:], indices[:2]
        for i, name in enumerate(self.names):
            image = self.root / 'images' / name
            mask = self.root / 'masks' / name
            image.parent.mkdir(exist_ok=True)
            mask.parent.mkdir(exist_ok=True)
            image.write_bytes(f'image {i}'.encode())
            mask.write_bytes(f'mask {i}'.encode())
            self.images.append(str(image))
            self.masks.append(str(mask))
            self.records.append({'file': name, 'original_index': i,
                                 'image_sha256': file_sha256(image), 'mask_sha256': file_sha256(mask),
                                 'image_md5': f'image_{i}', 'mask_md5': f'mask_{i}'})
        write_csv(self.folder / 'dataset_order.csv', self.records)
        write_csv(self.folder / 'train.csv', [{'file': self.names[i]} for i in self.tr])
        write_csv(self.folder / 'val.csv', [{'file': self.names[i]} for i in self.va])
        self.meta = {'schema_version': 1, 'split_seed': 55, 'counts': {'train': 8, 'val': 2},
                     'train_duplicate_groups': {'image': [], 'mask': []}, 'files': {}}
        self.cfg = Munch(seed=23, random_seed=55, split_manifest=str(self.folder),
                         preprocessing_id='raw', batch_size=2, num_workers=0,
                         dataset={'type': 'FIVES'}, save_dir=str(self.root / 'runs/B/seed23'))
        self.repin()

    def repin(self):
        for name in ('train.csv', 'val.csv', 'dataset_order.csv'):
            self.meta['files'][name] = {'sha256': file_sha256(self.folder / name)}
        (self.folder / 'split.json').write_text(json.dumps(self.meta), encoding='utf-8')
        self.cfg.split_manifest_sha256 = file_sha256(self.folder / 'split.json')

    def test_exact_legacy_order_all_seeds(self):
        for seed in (23, 42, 7):
            self.cfg.seed = seed
            self.assertEqual(manifest_indices(self.images, self.masks, self.cfg), (self.tr, self.va))

    def test_changed_csv_rejected_without_repair(self):
        path = self.folder / 'train.csv'
        path.write_text(path.read_text() + 'extra.png\n')
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            manifest_indices(self.images, self.masks, self.cfg)
        self.assertEqual(path.read_bytes(), before)

    def test_changed_metadata_rejected(self):
        (self.folder / 'split.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'metadata hash mismatch'):
            manifest_indices(self.images, self.masks, self.cfg)

    def test_missing_extra_or_reordered_dataset_rejected(self):
        for images in (self.images[:-1], self.images + ['extra.png'], list(reversed(self.images))):
            with self.assertRaisesRegex(ValueError, 'filenames/order'):
                manifest_indices(images, self.masks, self.cfg)

    def test_reordered_partition_rejected_even_after_repin(self):
        write_csv(self.folder / 'train.csv', [{'file': self.names[i]} for i in reversed(self.tr)])
        self.repin()
        with self.assertRaisesRegex(ValueError, 'historical split55'):
            manifest_indices(self.images, self.masks, self.cfg)

    def test_duplicate_overlap_rejected_even_after_repin(self):
        write_csv(self.folder / 'val.csv', [{'file': self.names[self.tr[0]]},
                                            {'file': self.names[self.va[1]]}])
        self.repin()
        with self.assertRaisesRegex(ValueError, 'overlap, omit, or add'):
            manifest_indices(self.images, self.masks, self.cfg)

    def test_crossing_duplicate_rejected_without_moving_samples(self):
        a, b = self.tr[0], self.va[0]
        for kind in ('image', 'mask'):
            with self.subTest(kind=kind):
                records = copy.deepcopy(self.records)
                records[b][f'{kind}_md5'] = records[a][f'{kind}_md5']
                write_csv(self.folder / 'dataset_order.csv', records)
                self.meta['train_duplicate_groups'] = {'image': [], 'mask': []}
                self.meta['train_duplicate_groups'][kind] = [sorted([self.names[a], self.names[b]])]
                self.repin()
                before = (self.folder / 'train.csv').read_bytes()
                with self.assertRaisesRegex(ValueError, 'Duplicate crosses partition'):
                    manifest_indices(self.images, self.masks, self.cfg)
                self.assertEqual((self.folder / 'train.csv').read_bytes(), before)

    def test_duplicate_within_partition_accepted(self):
        a, b = self.tr[:2]
        self.records[b]['image_md5'] = self.records[a]['image_md5']
        write_csv(self.folder / 'dataset_order.csv', self.records)
        self.meta['train_duplicate_groups']['image'] = [sorted([self.names[a], self.names[b]])]
        self.repin()
        self.assertEqual(manifest_indices(self.images, self.masks, self.cfg), (self.tr, self.va))

    def test_changed_raw_image_and_mask_rejected(self):
        for paths, label in ((self.images, 'Image'), (self.masks, 'Mask')):
            p = Path(paths[0])
            before = p.read_bytes()
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, label + ' content changed'):
                manifest_indices(self.images, self.masks, self.cfg)
            p.write_bytes(before)

    def test_unverified_preprocessing_rejected(self):
        self.cfg.preprocessing_id = 'lab_clahe'
        with self.assertRaisesRegex(ValueError, 'requires an explicit preprocessing_spec'):
            manifest_indices(self.images, self.masks, self.cfg)

    def test_loader_preserves_sampler_sequences_and_val_mode(self):
        dataset = DummyDataset(self.images, self.masks)
        train, val = fives_loader(dataset, self.cfg)
        self.assertEqual(dataset.mode, 'train')
        self.assertEqual(val.dataset.mode, 'val')
        expected_train = torch.utils.data.SubsetRandomSampler(
            self.tr, generator=torch.Generator().manual_seed(24))
        expected_val = torch.utils.data.SubsetRandomSampler(
            self.va, generator=torch.Generator().manual_seed(56))
        for _ in range(3):
            self.assertEqual(list(train.sampler), list(expected_train))
            self.assertEqual(list(val.sampler), list(expected_val))
        self.assertTrue(train.drop_last and val.drop_last)

    def test_weighted_sampling_excludes_validation(self):
        quality = self.root / 'quality.csv'
        write_csv(quality, [{'file': name, 'split': 'train', 'any_bad': '1'} for name in self.names])
        self.cfg.quality_weight = 3.0
        self.cfg.quality_csv = str(quality)
        train, _ = fives_loader(DummyDataset(self.images, self.masks), self.cfg)
        self.assertTrue(all(train.sampler.weights[i] == 0 for i in self.va))
        for _ in range(5):
            self.assertTrue(set(train.sampler).issubset(set(self.tr)))

    def test_implicit_or_invalid_seed_rejected(self):
        for seed in (None, True, -1, 2**32, '23'):
            cfg = dict(self.cfg, seed=seed)
            with self.assertRaises(ValueError):
                safety.check_training_request(cfg)

    def test_protected_destinations_never_created(self):
        for path in (safety.PROTECTED, safety.PROTECTED / 'nested', self.root / 'runs/A_raw',
                     self.root / 'backups/new', self.root / 'outside'):
            with self.assertRaises(ValueError):
                safety.check_new_run_path(path)
            self.assertFalse(path.exists())

    def test_existing_directory_and_records_untouched(self):
        run = Path(self.cfg.save_dir)
        run.mkdir(parents=True)
        sentinel = run / 'checkpoint-best.pth'
        sentinel.write_bytes(b'original checkpoint sentinel')
        before = sentinel.read_bytes()
        with self.assertRaises(FileExistsError):
            safety.claim_new_run(self.cfg)
        self.assertEqual(sentinel.read_bytes(), before)
        self.assertEqual(list(run.iterdir()), [sentinel])

    def test_exclusive_creation_rejects_second_claim(self):
        identity = safety.claim_new_run(self.cfg)
        self.assertEqual(identity['config']['seed'], 23)
        run = Path(self.cfg.save_dir)
        before = {p.name: p.read_bytes() for p in run.iterdir()}
        with self.assertRaises(FileExistsError):
            safety.claim_new_run(self.cfg)
        self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, before)

    def test_legacy_resume_not_silently_started(self):
        self.cfg.resume = 'legacy.pth'
        with self.assertRaisesRegex(ValueError, 'Legacy/implicit resume'):
            safety.check_training_request(self.cfg)
        self.assertFalse(Path(self.cfg.save_dir).exists())

    def test_trainer_refuses_existing_run_before_model_access(self):
        from trainer import Trainer
        Path(self.cfg.save_dir).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            Trainer(object(), self.cfg, None, None, None, 'cpu')

    def test_automation_only_launches_training_without_writing_config(self):
        spec = importlib.util.spec_from_file_location('checked_run_arms', ROOT / 'scripts/run_arms.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        configs = self.root / 'configs'
        configs.mkdir()
        from ruamel.yaml import YAML
        with (configs / 'B_lab_clahe.yaml').open('w') as stream:
            YAML(typ='safe').dump(dict(self.cfg), stream)
        argv = ['run_arms', '--arms', 'B_lab_clahe', '--seeds', '23',
                '--configs', str(configs), '--runs', str(self.root / 'runs')]
        before = (configs / 'B_lab_clahe.yaml').read_bytes()
        with patch.object(sys, 'argv', argv), patch.object(module.subprocess, 'run') as child, patch('builtins.print'):
            module.main()
        child.assert_called_once()
        self.assertEqual(Path(child.call_args.args[0][2]).name, 'run_pilot.py')
        self.assertFalse((self.root / 'runs').exists())
        self.assertEqual((configs / 'B_lab_clahe.yaml').read_bytes(), before)
        with patch.object(sys, 'argv', argv + ['--dry-run']), patch.object(module.subprocess, 'run') as child, patch('builtins.print'):
            module.main()
        child.assert_not_called()


class FrozenConfigChecks(unittest.TestCase):
    def test_five_configs_preserve_model_and_training_method(self):
        from ruamel.yaml import YAML
        for arm in ('A_raw', 'B_lab_clahe', 'C_green_clahe', 'D_illum_gamma', 'E_quality_aware'):
            with self.subTest(arm=arm):
                with (ROOT / 'configs' / f'{arm}.yaml').open(encoding='utf-8') as stream:
                    old = YAML(typ='safe').load(stream)
                with (ROOT / 'configs/frozen' / f'{arm}.yaml').open(encoding='utf-8') as stream:
                    new = YAML(typ='safe').load(stream)
                for key in ('model', 'loss', 'dataset', 'optimizer', 'lr_scheduler', 'size',
                            'batch_size', 'epochs', 'val_per_epochs', 'clahe', 'threshold',
                            'threshold_low', 'DTI', 'amp', 'tta', 'CCC', 'quality_aug', 'quality_weight'):
                    self.assertEqual(old.get(key), new.get(key), key)
                self.assertEqual((new['seed'], new['random_seed'], new['num_workers']), (23, 55, 2))
                self.assertEqual(new['save_period'], 10)
                self.assertEqual(new['seeds'], [23, 42, 7])

    def test_real_frozen_manifests_without_reading_images(self):
        from ruamel.yaml import YAML
        for arm in ('A_raw', 'B_lab_clahe', 'C_green_clahe', 'D_illum_gamma', 'E_quality_aware'):
            with self.subTest(arm=arm):
                with (ROOT / 'configs/frozen' / f'{arm}.yaml').open(encoding='utf-8') as stream:
                    cfg = YAML(typ='safe').load(stream)
                folder = (ROOT / 'benchmark' / cfg['split_manifest']).resolve()
                cfg['split_manifest'] = str(folder)
                with (folder / 'dataset_order.csv').open(newline='', encoding='utf-8-sig') as stream:
                    names = [row['file'] for row in csv.DictReader(stream)]
                # Filename-only check; do not read real image/mask files.
                fake_paths = [str(ROOT / 'unused_synthetic_path' / name) for name in names]
                train, val = manifest_indices(fake_paths, fake_paths, cfg, verify_content=False)
                self.assertEqual((len(train), len(val)), (480, 120))


if __name__ == '__main__':
    unittest.main(verbosity=2)

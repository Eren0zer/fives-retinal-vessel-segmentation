"""Small CPU tests of production Trainer resume; no FIVES data or U-Net runs."""
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import numpy as np
import torch
from munch import Munch
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler, WeightedRandomSampler
import trainer as trainer_module
from trainer import Trainer
from utils.losses import CE_DiceLoss
from utils import run_safety as safety
from utils import training_state as states


class SyntheticDataset(Dataset):
    def __init__(self, mode):
        self.mode = mode

    def __len__(self):
        return 8 if self.mode == 'train' else 4

    def __getitem__(self, index):
        mask = ((torch.arange(64).reshape(1, 8, 8) + index) % 3 == 0).float()
        image = (mask * 2 - 1).repeat(3, 1, 1)
        if self.mode == 'train':
            image = image + torch.rand_like(image) * .03 + random.random() * .01 + np.random.random() * .01
        return image, mask


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1)
        self.norm = torch.nn.BatchNorm2d(1)
        self.dropout = torch.nn.Dropout2d(.2)
        with torch.no_grad():
            self.conv.weight.fill_(.2)
            self.conv.bias.zero_()

    def forward(self, image):
        return self.dropout(self.norm(self.conv(image)))


class QuietProgress:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_description(self, description):
        pass


class QuietWriter:
    def __init__(self, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass


class ScalerStateProbe:
    """State round-trip probe only; it does not test CUDA AMP arithmetic."""
    def __init__(self, enabled=True):
        self.value = {'scale': 128.0, 'growth_tracker': 0}

    def state_dict(self):
        return dict(self.value)

    def load_state_dict(self, value):
        self.value = dict(value)


class ProbeTrainer(Trainer):
    def _train_epoch(self, epoch):
        self.model.train()
        for image, mask in self.train_loader:
            self.optimizer.zero_grad()
            loss = self.loss(self.model(image), mask)
            loss.backward()
            with self.optimizer_counters.attempt():
                self.optimizer.step()
        self.lr_scheduler.step()
        if self.CFG.amp:
            self.scaler.value['growth_tracker'] += 1
            self.scaler.value['scale'] *= 2

    def _valid_epoch(self, epoch):
        self.model.eval()
        # Exhaust the actual validation sampler/generator at each epoch.
        for image, mask in self.val_loader:
            with torch.no_grad():
                self.model(image)
        # Ties deliberately exercise the existing strict greater-than rule.
        return {'val_loss': .1, 'F1': .8}


def seed_everything(seed=23):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResumeChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fives_resume_synthetic_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.object(safety, 'ROOT', self.root).start()
        patch.object(safety, 'PROTECTED', self.root / 'runs/A_raw/seed23').start()
        patch.object(trainer_module, 'tqdm', QuietProgress).start()
        patch.object(trainer_module.tensorboard, 'SummaryWriter', QuietWriter).start()
        patch.object(trainer_module.logger, 'info').start()
        self.threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, self.threads)
        torch.set_num_threads(1)
        hash_seed = os.environ.get('PYTHONHASHSEED')
        self.addCleanup(self.restore_hash_seed, hash_seed)

    @staticmethod
    def restore_hash_seed(value):
        if value is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = value

    def cfg(self, name, amp=False):
        return Munch(model={'type': 'TinyNet', 'args': {}},
                     loss={'type': 'CE_DiceLoss', 'args': {}},
                     dataset={'type': 'SYNTHETIC'},
                     optimizer={'type': 'Adam', 'args': {'lr': 1e-3, 'weight_decay': 1e-5}},
                     lr_scheduler={'type': 'CosineAnnealingLR', 'args': {'T_max': 4}},
                     seed=23, random_seed=55, size=8, batch_size=2, num_workers=0,
                     epochs=4, val_per_epochs=1, save_period=2, threshold=.5, amp=amp,
                     save_dir=str(self.root / 'runs' / name / 'seed23'))

    def make(self, cfg, resume=None, weighted=False, cls=Trainer, device='cpu'):
        # Reconstruct objects as a fresh process would, then restore saved RNG.
        seed_everything()
        model = TinyNet()
        with patch('torch.cuda.is_available', return_value=False):
            loss = CE_DiceLoss()
        loss = loss.to(device)
        train_data, val_data = SyntheticDataset('train'), SyntheticDataset('val')
        if weighted:
            sampler = WeightedRandomSampler([1., 3.] * 4, num_samples=8, replacement=True,
                                            generator=torch.Generator().manual_seed(24))
        else:
            sampler = SubsetRandomSampler(list(range(8)), generator=torch.Generator().manual_seed(24))
        worker_args = {'num_workers': cfg.num_workers}
        if cfg.num_workers:
            worker_args['multiprocessing_context'] = 'spawn'
        train = DataLoader(train_data, sampler=sampler, batch_size=2, drop_last=True,
                           **worker_args, pin_memory=torch.device(device).type == 'cuda',
                           generator=torch.Generator().manual_seed(25))
        val = DataLoader(val_data, sampler=SubsetRandomSampler(list(range(4)),
                         generator=torch.Generator().manual_seed(56)), batch_size=2, drop_last=True,
                         **worker_args, pin_memory=torch.device(device).type == 'cuda',
                         generator=torch.Generator().manual_seed(57))
        result = cls(model, cfg, loss, train, val, device, resume=resume)
        self.addCleanup(result.run_lock.close)
        self.addCleanup(result.writer.close)
        return result

    def pointer(self, cfg):
        return Path(cfg.save_dir) / cfg.dataset['type'] / cfg.loss['type'] / 'resume.json'

    def payload(self, cfg):
        pointer = json.loads(self.pointer(cfg).read_text())
        path = states.reference_path(self.pointer(cfg).parent, pointer['last'])
        return torch.load(path, map_location='cpu', weights_only=False)

    def assert_nested_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            self.assertTrue(np.array_equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(a, b)

    def assert_equivalent(self, full, resumed):
        a, b = self.payload(full), self.payload(resumed)
        for key in ('epoch', 'state_dict', 'optimizer', 'lr_scheduler', 'amp_scaler',
                    'best_f1', 'best_epoch', 'metrics_history', 'rng', 'loaders', 'environment',
                    'optimizer_step_counters'):
            with self.subTest(state=key):
                self.assert_nested_equal(a[key], b[key])
        self.assertEqual((Path(full.save_dir) / 'val_metrics.csv').read_bytes(),
                         (Path(resumed.save_dir) / 'val_metrics.csv').read_bytes())
        self.assertEqual((Path(full.save_dir) / 'optimizer_steps.csv').read_bytes(),
                         (Path(resumed.save_dir) / 'optimizer_steps.csv').read_bytes())
        best_a = torch.load(self.pointer(full).parent / 'checkpoint-best.pth', weights_only=False)
        best_b = torch.load(self.pointer(resumed).parent / 'checkpoint-best.pth', weights_only=False)
        self.assertEqual(best_a['epoch'], best_b['epoch'])
        self.assert_nested_equal(best_a['state_dict'], best_b['state_dict'])

    def test_production_training_loop_exact_resume_cpu(self):
        full, interrupted = self.cfg('full'), self.cfg('interrupted')
        self.make(full).train()
        self.make(interrupted).train(stop_after_epoch=2)
        resumed = self.make(interrupted, resume=self.pointer(interrupted))
        self.assertEqual(resumed.start_epoch, 3)
        resumed.train()
        self.assert_equivalent(full, interrupted)

    def test_weighted_sampling_exact_resume_cpu(self):
        full, interrupted = self.cfg('weighted_full'), self.cfg('weighted_interrupted')
        self.make(full, weighted=True).train()
        self.make(interrupted, weighted=True).train(stop_after_epoch=2)
        self.make(interrupted, weighted=True, resume=self.pointer(interrupted)).train()
        self.assert_equivalent(full, interrupted)

    def test_scaler_state_roundtrip_and_best_tie(self):
        full, interrupted = self.cfg('scale_full', amp=True), self.cfg('scale_interrupted', amp=True)
        with patch.object(torch.cuda.amp, 'GradScaler', ScalerStateProbe):
            self.make(full, cls=ProbeTrainer).train()
            self.make(interrupted, cls=ProbeTrainer).train(stop_after_epoch=2)
            resumed = self.make(interrupted, cls=ProbeTrainer, resume=self.pointer(interrupted))
            self.assertEqual(resumed.scaler.value, {'scale': 512., 'growth_tracker': 2})
            resumed.train()
        self.assert_equivalent(full, interrupted)
        self.assertEqual(self.payload(interrupted)['best_epoch'], 1)

    def test_config_protocol_changes_rejected(self):
        cfg = self.cfg('config_guard')
        self.make(cfg).train(stop_after_epoch=1)
        baseline = (Path(cfg.save_dir) / 'config.yaml').read_bytes()
        for key, value in (
            ('seed', 42), ('epochs', 5), ('amp', True), ('threshold', .4),
            ('model', {'type': 'Other', 'args': {}}),
            ('loss', {'type': 'Other', 'args': {}}),
            ('optimizer', {'type': 'SGD', 'args': {'lr': .01}}),
            ('lr_scheduler', {'type': 'StepLR', 'args': {'step_size': 1}}),
        ):
            with self.subTest(field=key):
                changed = copy.deepcopy(cfg)
                changed[key] = value
                with self.assertRaisesRegex(ValueError, 'config mismatch'):
                    safety.check_training_request(changed, resume=self.pointer(cfg))
        self.assertEqual((Path(cfg.save_dir) / 'config.yaml').read_bytes(), baseline)

    def test_changed_source_and_recorded_config_rejected(self):
        cfg = self.cfg('source_guard')
        self.make(cfg).train(stop_after_epoch=1)
        folder = self.root / 'benchmark'
        folder.mkdir()
        changed = folder / 'changed.py'
        changed.write_text('# changed source')
        with self.assertRaisesRegex(ValueError, 'source code changed'):
            safety.check_training_request(cfg, resume=self.pointer(cfg))
        changed.unlink()
        path = Path(cfg.save_dir) / 'config.yaml'
        original = path.read_bytes()
        path.write_bytes(original.replace(b'seed: 23', b'seed: 42'))
        with self.assertRaisesRegex(ValueError, 'config.yaml was changed'):
            safety.check_training_request(cfg, resume=self.pointer(cfg))

    def test_environment_and_sampler_changes_rejected(self):
        cfg = self.cfg('environment_guard')
        self.make(cfg).train(stop_after_epoch=1)
        real_environment = states.environment
        with patch.object(states, 'environment', side_effect=lambda device: dict(real_environment(device), torch='changed')):
            with self.assertRaisesRegex(ValueError, 'Runtime environment changed'):
                self.make(cfg, resume=self.pointer(cfg))
        with self.assertRaisesRegex(ValueError, 'loader/sampler changed'):
            self.make(cfg, resume=self.pointer(cfg), weighted=True)

    def test_legacy_weights_and_protected_A_cannot_resume(self):
        cfg = self.cfg('legacy')
        run = Path(cfg.save_dir)
        run.mkdir(parents=True)
        legacy = run / 'checkpoint-best.pth'
        legacy.write_bytes(b'legacy sentinel')
        with self.assertRaisesRegex(ValueError, 'Legacy/incomplete'):
            safety.check_training_request(cfg, resume=legacy)
        self.assertEqual(legacy.read_bytes(), b'legacy sentinel')
        cfg.save_dir = str(safety.PROTECTED)
        with self.assertRaisesRegex(ValueError, 'Protected'):
            safety.check_training_request(cfg, resume=legacy)
        self.assertFalse(safety.PROTECTED.exists())

    def test_payload_corruption_rejected(self):
        cfg = self.cfg('corruption')
        self.make(cfg).train(stop_after_epoch=1)
        pointer = json.loads(self.pointer(cfg).read_text())
        path = states.reference_path(self.pointer(cfg).parent, pointer['last'])
        path.write_bytes(b'corrupted synthetic checkpoint')
        with self.assertRaisesRegex(ValueError, 'payload hash mismatch'):
            self.make(cfg, resume=self.pointer(cfg))

    def test_prefix_metrics_and_missing_best_export_recovered(self):
        cfg = self.cfg('recover_exports')
        self.make(cfg).train(stop_after_epoch=2)
        path = Path(cfg.save_dir) / 'val_metrics.csv'
        original = path.read_bytes()
        path.write_bytes(b'\r\n'.join(original.split(b'\r\n')[:2]) + b'\r\n')
        best = self.pointer(cfg).parent / 'checkpoint-best.pth'
        best.unlink()
        resumed = self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(best.is_file())
        resumed.train()
        with path.open(newline='') as stream:
            self.assertEqual([int(row['epoch']) for row in csv.DictReader(stream)], [1, 2, 3, 4])

    def test_unrecognized_metric_edits_rejected(self):
        cfg = self.cfg('metric_guard')
        self.make(cfg).train(stop_after_epoch=1)
        path = Path(cfg.save_dir) / 'val_metrics.csv'
        lines = path.read_bytes().splitlines(keepends=True)
        lines[1] = lines[1].replace(b'1,', b'99,', 1)
        path.write_bytes(b''.join(lines))
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'not a prefix'):
            self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(), before)

    def test_failure_before_commit_keeps_previous_epoch(self):
        cfg = self.cfg('failure_before_commit')
        self.make(cfg).train(stop_after_epoch=1)
        pointer_before = self.pointer(cfg).read_bytes()
        resumed = self.make(cfg, resume=self.pointer(cfg))
        with patch.object(states, 'atomic_json', side_effect=OSError('synthetic pointer write interruption')):
            with self.assertRaises(OSError):
                resumed.train(stop_after_epoch=2)
        self.assertEqual(self.pointer(cfg).read_bytes(), pointer_before)
        resumed = self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(resumed.start_epoch, 2)
        resumed.train()
        full = self.cfg('before_commit_reference')
        self.make(full).train()
        self.assert_equivalent(full, cfg)

    def test_failure_after_commit_recovers_committed_epoch(self):
        cfg = self.cfg('failure_after_commit')
        self.make(cfg).train(stop_after_epoch=1)
        resumed = self.make(cfg, resume=self.pointer(cfg))
        with patch.object(states, 'sync_exports', side_effect=OSError('synthetic export interruption')):
            with self.assertRaises(OSError):
                resumed.train(stop_after_epoch=2)
        resumed = self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(resumed.start_epoch, 3)
        resumed.train()
        full = self.cfg('after_commit_reference')
        self.make(full).train()
        self.assert_equivalent(full, cfg)

    def test_atomic_write_failure_preserves_original_file(self):
        path = self.root / 'atomic.json'
        path.write_bytes(b'original')
        def fail(stream):
            stream.write(b'incomplete')
            raise OSError('synthetic disk failure')
        with self.assertRaises(OSError):
            states.atomic_write(path, fail)
        self.assertEqual(path.read_bytes(), b'original')
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_concurrent_lock_and_completed_run_rejected(self):
        cfg = self.cfg('lock_guard')
        run = self.make(cfg)
        with self.assertRaisesRegex(RuntimeError, 'locked'):
            states.RunLock(cfg.save_dir)
        run.train()
        with self.assertRaisesRegex(ValueError, 'already complete'):
            safety.check_training_request(cfg, resume=self.pointer(cfg))

    def test_persistent_workers_are_not_claimed_exact(self):
        loader = DataLoader(SyntheticDataset('train'), batch_size=2, num_workers=1,
                            persistent_workers=True)
        with self.assertRaisesRegex(ValueError, 'persistent_workers=False'):
            states.loader_state(loader)


if __name__ == '__main__':
    unittest.main(verbosity=2)

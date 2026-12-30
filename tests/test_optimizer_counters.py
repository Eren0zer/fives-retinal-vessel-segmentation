"""Tiny synthetic CPU/CUDA counter checks. No FIVES data or U-Net training."""
import contextlib
import copy
import csv
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from utils.optimizer_counters import OptimizerCounters, validate_state
from utils import training_state as states
from test_resume import ResumeChecks, seed_everything
import trainer as trainer_module


class SyntheticSkippingScaler:
    """Controlled CPU skip schedule; NOT a substitute for real CUDA AMP tests."""
    def __init__(self, enabled=True):
        self.calls = 0

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        if self.calls % 3 != 1:
            return optimizer.step()

    def update(self):
        self.calls += 1

    def state_dict(self):
        return {'synthetic_calls': self.calls}

    def load_state_dict(self, state):
        self.calls = state['synthetic_calls']


class LedgerChecks(unittest.TestCase):
    def make(self, amp=False):
        p = torch.nn.Parameter(torch.tensor([1.]))
        optimizer = torch.optim.Adam([p], lr=.01)
        ledger = OptimizerCounters(optimizer, amp=amp)
        self.addCleanup(ledger.close)
        return p, optimizer, ledger

    def test_nonamp_all_attempts_successful(self):
        p, optimizer, ledger = self.make()
        ledger.begin_epoch(1, 3)
        for _ in range(3):
            optimizer.zero_grad()
            p.square().sum().backward()
            with ledger.attempt():
                optimizer.step()
        row = ledger.finish_epoch()
        self.assertEqual((row['attempts'], row['successful_updates'], row['amp_skipped']), (3, 3, 0))
        validate_state(ledger.state_dict(), epoch=1, amp=False, planned=3)

    def test_amp_synthetic_skip_and_cumulative_counts(self):
        p, optimizer, ledger = self.make(amp=True)
        for epoch in (1, 2):
            ledger.begin_epoch(epoch, 3)
            for skip in (False, True, False):
                optimizer.zero_grad()
                p.square().sum().backward()
                with ledger.attempt():
                    if not skip:
                        optimizer.step()
            ledger.finish_epoch()
        self.assertEqual(ledger.totals, dict(attempts=6, successful_updates=4, amp_skipped=2))
        validate_state(ledger.state_dict(), epoch=2, amp=True, planned=3)

    def test_ledger_does_not_change_adam_scheduler_or_rng(self):
        def run(observe, amp):
            state = torch.get_rng_state().clone()
            p = torch.nn.Parameter(torch.tensor([1., -2.]))
            optimizer = torch.optim.Adam([p], lr=.01, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
            scaler = SyntheticSkippingScaler()
            ledger = OptimizerCounters(optimizer, amp=amp) if observe else None
            try:
                for epoch in (1, 2):
                    if ledger:
                        ledger.begin_epoch(epoch, 3)
                    for _ in range(3):
                        optimizer.zero_grad()
                        loss = p.square().sum()
                        scaler.scale(loss).backward() if amp else loss.backward()
                        with ledger.attempt() if ledger else contextlib.nullcontext():
                            if amp:
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                optimizer.step()
                    scheduler.step()
                    if ledger:
                        ledger.finish_epoch()
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                return p.detach().clone(), copy.deepcopy(optimizer.state_dict()), scheduler.state_dict(), scaler.state_dict()
            finally:
                if ledger:
                    ledger.close()
        for amp in (False, True):
            a, b = run(False, amp), run(True, amp)
            self.assertTrue(torch.equal(a[0], b[0]))
            self.assertEqual(a[2:], b[2:])
            for key in a[1]['state']:
                for name in a[1]['state'][key]:
                    self.assertTrue(torch.equal(a[1]['state'][key][name], b[1]['state'][key][name]))
            self.assertEqual(a[1]['param_groups'], b[1]['param_groups'])

    def test_partial_epoch_and_nonamp_missing_step_rejected(self):
        _, _, ledger = self.make()
        ledger.begin_epoch(1, 2)
        with self.assertRaisesRegex(ValueError, 'Non-AMP'):
            with ledger.attempt():
                pass
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            ledger.finish_epoch()
        with self.assertRaisesRegex(ValueError, 'partial'):
            ledger.state_dict()

    def test_tampered_totals_history_and_amp_rejected(self):
        p, optimizer, ledger = self.make()
        ledger.begin_epoch(1, 1)
        p.sum().backward()
        with ledger.attempt():
            optimizer.step()
        ledger.finish_epoch()
        original = ledger.state_dict()
        for change in ('total', 'history', 'amp', 'epoch'):
            state = copy.deepcopy(original)
            if change == 'total':
                state['totals']['attempts'] += 1
            elif change == 'history':
                state['history'][0]['successful_updates'] = 0
            elif change == 'amp':
                state['amp'] = True
            else:
                state['history'][0]['epoch'] = 2
            with self.assertRaises(ValueError):
                validate_state(state, epoch=1, amp=False, planned=1)
        with self.assertRaisesRegex(ValueError, 'historical'):
            validate_state(None, epoch=1, amp=False, planned=1)


class CounterTrainerChecks(ResumeChecks):
    def test_counter_production_cpu_resume(self):
        full, interrupted = self.cfg('counter_full'), self.cfg('counter_interrupted')
        self.make(full).train()
        self.make(interrupted).train(stop_after_epoch=2)
        self.make(interrupted, resume=self.pointer(interrupted)).train()
        self.assert_equivalent(full, interrupted)
        self.assertEqual(self.payload(interrupted)['optimizer_step_counters']['totals'],
                         dict(attempts=16, successful_updates=16, amp_skipped=0))

    def test_counter_synthetic_amp_skips_resume(self):
        full, interrupted = self.cfg('skip_full', amp=True), self.cfg('skip_interrupted', amp=True)
        with patch.object(torch.cuda.amp, 'GradScaler', SyntheticSkippingScaler), \
             patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: contextlib.nullcontext()), \
             patch.object(torch, 'autocast', side_effect=lambda **kw: contextlib.nullcontext()):
            self.make(full).train()
            self.make(interrupted).train(stop_after_epoch=2)
            self.make(interrupted, resume=self.pointer(interrupted)).train()
        self.assert_equivalent(full, interrupted)
        self.assertEqual(self.payload(interrupted)['optimizer_step_counters']['totals'],
                         dict(attempts=16, successful_updates=11, amp_skipped=5))

    def test_counter_csv_recovery_and_tampering(self):
        cfg = self.cfg('counter_csv')
        self.make(cfg).train(stop_after_epoch=2)
        path = Path(cfg.save_dir) / 'optimizer_steps.csv'
        original = path.read_bytes()
        path.write_bytes(original.splitlines(keepends=True)[0])
        restored = self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(), original)
        restored.writer.close()
        restored.run_lock.close()
        path.write_bytes(original.replace(b'1,4,4,4,0,', b'1,4,4,3,1,', 1))
        tampered = path.read_bytes()
        self.assertNotEqual(tampered, original)
        with self.assertRaisesRegex(ValueError, 'not a prefix'):
            self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(), tampered)

    def test_counter_partial_epoch_is_discarded_on_resume(self):
        cfg = self.cfg('partial_counter')
        self.make(cfg).train(stop_after_epoch=1)
        pointer = self.pointer(cfg).read_bytes()
        run = self.make(cfg, resume=self.pointer(cfg))
        original = run.optimizer.step
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError('synthetic mid-epoch stop')
            return original(*args, **kwargs)
        # The already-wrapped optimizer step still invokes its registered post-hook.
        with patch.object(run.optimizer, 'step', side_effect=interrupted):
            with self.assertRaisesRegex(OSError, 'mid-epoch'):
                run.train()
        self.assertEqual(self.pointer(cfg).read_bytes(), pointer)
        resumed = self.make(cfg, resume=self.pointer(cfg))
        self.assertEqual(resumed.optimizer_counters.totals['attempts'], 4)
        resumed.train()
        full = self.cfg('partial_counter_reference')
        self.make(full).train()
        self.assert_equivalent(full, cfg)


class CudaCounterChecks(unittest.TestCase):
    def execute(self, observe):
        p = torch.nn.Parameter(torch.tensor([1., -2.], device='cuda'))
        optimizer = torch.optim.Adam([p], lr=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        ledger = OptimizerCounters(optimizer, amp=True) if observe else None
        self.assertTrue(scaler.is_enabled())
        try:
            for epoch in (1, 2):
                if ledger:
                    ledger.begin_epoch(epoch, 3)
                for index in range(3):
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast(enabled=True):
                        loss = p.square().sum()
                    scaler.scale(loss).backward()
                    if index == 1:
                        p.grad.fill_(float('inf'))  # Real GradScaler must skip this optimizer step.
                    with ledger.attempt() if ledger else contextlib.nullcontext():
                        scaler.step(optimizer)
                        scaler.update()
                scheduler.step()
                if ledger:
                    ledger.finish_epoch()
            return p.detach().cpu(), optimizer.state_dict(), scheduler.state_dict(), scaler.state_dict(), ledger.state_dict() if ledger else None
        finally:
            if ledger:
                ledger.close()

    def test_real_cuda_amp_skip_counts_and_observational_equivalence(self):
        a, b = self.execute(False), self.execute(True)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertEqual(a[2:4], b[2:4])
        for key in a[1]['state']:
            for name in a[1]['state'][key]:
                self.assertTrue(torch.equal(a[1]['state'][key][name], b[1]['state'][key][name]))
        self.assertEqual(b[4]['totals'], dict(attempts=6, successful_updates=4, amp_skipped=2))


if __name__ == '__main__':
    use_cuda = '--cuda' in sys.argv
    if use_cuda:
        sys.argv.remove('--cuda')
        if not torch.cuda.is_available():
            print('OPTIMIZER CUDA CHECKS: BLOCKED; no CPU fallback or skipped PASS')
            sys.exit(2)
        # Actual CUDA resume is also exercised using the production Trainer, tiny net, zero workers.
        from test_resume_cuda import CudaResumeChecks
        suite = unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromTestCase(CudaCounterChecks),
            CudaResumeChecks('test_cuda_amp_subset_resume')])
    else:
        suite = unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromTestCase(LedgerChecks),
            *[CounterTrainerChecks(name) for name in (
                'test_counter_production_cpu_resume', 'test_counter_synthetic_amp_skips_resume',
                'test_counter_csv_recovery_and_tampering', 'test_counter_partial_epoch_is_discarded_on_resume')],
            *[ResumeChecks(name) for name in (
                'test_scaler_state_roundtrip_and_best_tie',
                'test_failure_before_commit_keeps_previous_epoch',
                'test_failure_after_commit_recovers_committed_epoch')]])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(('OPTIMIZER CUDA CHECKS: ' if use_cuda else 'OPTIMIZER CPU CHECKS: ') +
          ('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Tiny synthetic runs only; no FIVES images, A checkpoints or official-test performance.')
    sys.exit(0 if result.wasSuccessful() else 1)

"""Two-worker spawn resume checks, using tiny synthetic CPU runs only.

Kept separate from the fast suite because Windows worker startup is relatively
expensive. No real images, pretrained model or official-test metrics are used.
"""
import multiprocessing
import sys
import unittest

from test_resume import ResumeChecks


class WorkerResumeChecks(ResumeChecks):
    def cfg(self, name, amp=False):
        cfg = super().cfg(name, amp=amp)
        cfg.num_workers = 2
        cfg.epochs = 2
        cfg.val_per_epochs = 2
        cfg.lr_scheduler['args']['T_max'] = 2
        return cfg

    def compare_with_workers(self, weighted):
        kind = 'weighted' if weighted else 'subset'
        full = self.cfg(f'{kind}_spawn_full')
        interrupted = self.cfg(f'{kind}_spawn_interrupted')
        uninterrupted = self.make(full, weighted=weighted)
        self.assertEqual(uninterrupted.train_loader.num_workers, 2)
        self.assertEqual(uninterrupted.val_loader.num_workers, 2)
        self.assertEqual(uninterrupted.train_loader.multiprocessing_context.get_start_method(), 'spawn')
        self.assertFalse(uninterrupted.train_loader.persistent_workers)
        uninterrupted.train()
        self.make(interrupted, weighted=weighted).train(stop_after_epoch=1)
        resumed = self.make(interrupted, weighted=weighted, resume=self.pointer(interrupted))
        self.assertEqual(resumed.start_epoch, 2)
        resumed.train()
        self.assert_equivalent(full, interrupted)

    def test_two_worker_spawn_subset_resume(self):
        self.compare_with_workers(weighted=False)

    def test_two_worker_spawn_weighted_resume(self):
        self.compare_with_workers(weighted=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    # Explicit selection: do not rerun the inherited 15 tests with worker=2.
    suite = unittest.TestSuite([
        WorkerResumeChecks('test_two_worker_spawn_subset_resume'),
        WorkerResumeChecks('test_two_worker_spawn_weighted_resume'),
    ])
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    print('TWO-WORKER SPAWN CHECKS: ' + ('PASS' if outcome.wasSuccessful() else 'FAIL'), flush=True)
    print('Synthetic CPU runs only; no FIVES training or official-test performance.', flush=True)
    sys.exit(0 if outcome.wasSuccessful() else 1)

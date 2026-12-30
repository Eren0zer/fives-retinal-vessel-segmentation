"""Real CUDA AMP resume tests on a tiny synthetic network, never on A/FIVES.

Uses the production Trainer, actual CUDA autocast/GradScaler, Adam and cosine
scheduler. No tolerances are relaxed and no backend policy is changed.
"""
import multiprocessing
import sys
import unittest

import torch
from test_resume import ResumeChecks


class CudaResumeChecks(ResumeChecks):
    def assert_nested_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.is_tensor(b), 'Saved tensor type changed')
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(tuple(a.shape), tuple(b.shape))
            if not torch.equal(a, b):
                left, right = a.detach().cpu(), b.detach().cpu()
                max_abs = float((left.double() - right.double()).abs().max()) if left.numel() else 0.0
                self.fail(f'Tensor values differ: shape={tuple(a.shape)}, dtype={a.dtype}, '
                          f'max_abs={max_abs:.12g}, unequal={int((left != right).sum())}')
        else:
            super().assert_nested_equal(a, b)

    def compare_cuda(self, weighted, workers):
        kind = 'weighted' if weighted else 'subset'
        full = self.cfg(f'cuda_{kind}_{workers}_full', amp=True)
        interrupted = self.cfg(f'cuda_{kind}_{workers}_interrupted', amp=True)
        for cfg in (full, interrupted):
            cfg.num_workers = workers
            if workers:
                # Limit Windows spawn startup cost, not the real A protocol.
                cfg.epochs = 2
                cfg.val_per_epochs = 2
                cfg.lr_scheduler['args']['T_max'] = 2
        boundary = 1 if workers else 2
        device = torch.device('cuda:0')
        dtypes = []

        def observe_autocast(module, args, output):
            dtypes.append(output.dtype)

        uninterrupted = self.make(full, weighted=weighted, device=device)
        self.assertTrue(uninterrupted.scaler.is_enabled(), 'Real CUDA GradScaler must be enabled')
        self.assertEqual(next(uninterrupted.model.parameters()).device.type, 'cuda')
        self.assertEqual(uninterrupted.train_loader.num_workers, workers)
        self.assertTrue(uninterrupted.train_loader.pin_memory)
        if workers:
            self.assertEqual(uninterrupted.train_loader.multiprocessing_context.get_start_method(), 'spawn')
        handle = uninterrupted.model.conv.register_forward_hook(observe_autocast)
        try:
            uninterrupted.train()
        finally:
            handle.remove()
        self.assertTrue(dtypes and all(dtype == torch.float16 for dtype in dtypes),
                        f'CUDA autocast did not produce the expected FP16 convolution outputs: {dtypes}')

        self.make(interrupted, weighted=weighted, device=device).train(stop_after_epoch=boundary)
        saved = self.payload(interrupted)
        self.assertIsNotNone(saved['rng']['torch_cuda'])
        self.assertTrue(saved['amp_scaler'] and 'scale' in saved['amp_scaler'])
        resumed = self.make(interrupted, weighted=weighted, device=device,
                            resume=self.pointer(interrupted))
        self.assertTrue(resumed.scaler.is_enabled())
        self.assertEqual(resumed.start_epoch, boundary + 1)
        self.assertEqual(resumed.scaler.state_dict(), saved['amp_scaler'])
        self.assert_nested_equal(torch.cuda.get_rng_state_all(), saved['rng']['torch_cuda'])
        resumed.train()
        torch.cuda.synchronize(device)
        self.assert_equivalent(full, interrupted)

    def test_cuda_amp_subset_resume(self):
        self.compare_cuda(weighted=False, workers=0)

    def test_cuda_amp_two_worker_weighted_resume(self):
        self.compare_cuda(weighted=True, workers=2)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    if not torch.cuda.is_available():
        print('CUDA AMP CHECKS: BLOCKED (CUDA unavailable; no CPU fallback or skipped PASS)', flush=True)
        sys.exit(2)
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch: {torch.__version__}', flush=True)
    # Explicit selection; do not run inherited CPU-only tests on this entrypoint.
    suite = unittest.TestSuite([
        CudaResumeChecks('test_cuda_amp_subset_resume'),
        CudaResumeChecks('test_cuda_amp_two_worker_weighted_resume'),
    ])
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    print('CUDA AMP CHECKS: ' + ('PASS' if outcome.wasSuccessful() else 'FAIL'), flush=True)
    print('Tiny synthetic network only; A checkpoints and FIVES/test data were not used.', flush=True)
    print('Passing here does not establish bitwise equivalence for a full U-Net run.', flush=True)
    sys.exit(0 if outcome.wasSuccessful() else 1)

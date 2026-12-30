"""Optional tiny CUDA/AMP resume check; no FIVES or U-Net."""
import sys
import unittest

import torch
from test_factorial import FactorialChecks


class CUDAChecks(FactorialChecks):
    device='cuda'
    resume_policies=(True,)

    def cfg(self,*args,**kwargs):
        cfg=super().cfg(*args,**kwargs);cfg.epochs=2;cfg.lr_scheduler['args']['T_max']=2
        return cfg


if __name__=='__main__':
    if not torch.cuda.is_available():
        print('CUDA unavailable; this check did NOT pass or run.');sys.exit(2)
    suite=unittest.TestSuite([CUDAChecks('test_cpu_resume_preserves_model_rng_scheduler_and_audits')])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print('E FACTORIAL CUDA AMP CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'),flush=True)
    print('Tiny synthetic network only; does not guarantee bitwise equivalence for full U-Net.',flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)

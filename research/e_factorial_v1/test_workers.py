"""Synthetic two-worker spawn/resume checks; never FIVES images or U-Net."""
import multiprocessing
import sys
import unittest

from test_factorial import FactorialChecks


class SpawnChecks(FactorialChecks):
    workers=2

    def cfg(self,*args,**kwargs):
        cfg=super().cfg(*args,**kwargs);cfg.epochs=2;cfg.lr_scheduler['args']['T_max']=2
        return cfg


if __name__=='__main__':
    multiprocessing.freeze_support()
    suite=unittest.TestSuite([SpawnChecks('test_cpu_resume_preserves_model_rng_scheduler_and_audits'),
                             SpawnChecks('test_e1_e3_actual_draws_and_geometry_match')])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print('E FACTORIAL TWO-WORKER CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'),flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)

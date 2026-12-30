"""Reuse the tested quality loss/epoch loop with a separate full-run gate."""
import random
import time
from pathlib import Path
import numpy as np
import torch
from munch import Munch
from .contract import verify_configuration, verify_runtime_sources, ROOT
from .lineage import completed_run
from research.final_eval_v1.common import require
from research.quality_conditioning_v1.integration_v1.contract import verify_contract
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.integration_v1.pilot import initialized_model
from research.quality_conditioning_v1.integration_v1.data_adapter import frozen_loaders
from research.quality_conditioning_v1.integration_v1.losses import QualityObjective
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe, windows_memory_sample
from research.quality_conditioning_v1.integration_v1.trainer_adapter import QualityTrainer
from benchmark.trainer import Trainer
from utils.training_state import atomic_json


class FullTrainer(QualityTrainer):
    def __init__(self, model, cfg, contract, train_loader, val_loader, device, resume=None):
        verify_runtime_sources(cfg)
        if cfg['quality']['execution_kind'] == 'synthetic':
            super().__init__(model, cfg, contract, train_loader, val_loader, device, resume)
            return
        require(resume is None, 'This full-run entry supports fresh starts only')
        verify_configuration(cfg, authorized=True)
        verify_contract(cfg, contract)
        require(str(device) == 'cuda' and model.arm == cfg['quality']['arm'] and
                getattr(model, 'initialization_sha256', None) == cfg['quality']['initialization']['sha256'],
                'Full run requires CUDA and the verified initialized arm')
        require(len(train_loader) == 120 and len(val_loader) == 30, 'Loader budget changed')
        self.resources = ResourceProbe()
        self.quality_contract = contract
        self.objective = QualityObjective(cfg['quality']['positive_weights']).to(device)
        # Reuse run claiming, locks, optimizer, counters and transactional commits.
        Trainer.__init__(self, model, cfg, self.objective, train_loader, val_loader, device)

    def _train_epoch(self, epoch):
        verify_runtime_sources(self.CFG)
        return super()._train_epoch(epoch)

    def _valid_epoch(self, epoch):
        from .statistics import quality_diagnostics
        logits, targets = [], []

        def capture_quality(module, inputs, output):
            model_output, _, target = inputs
            if model_output.quality_logits is not None:
                logits.append(model_output.quality_logits.detach().float().cpu().numpy())
                targets.append(target.detach().cpu().numpy())

        handle = self.objective.register_forward_hook(capture_quality)
        try:
            result = super()._valid_epoch(epoch)
        finally:
            handle.remove()
        if logits:
            result.update(quality_diagnostics(np.concatenate(logits), np.concatenate(targets)))
        verify_runtime_sources(self.CFG)
        return result


def preflight(cfg):
    verify_configuration(cfg)
    require(not Path(cfg['save_dir']).exists(), 'Full run destination already exists')
    sample = windows_memory_sample()
    # System RAM/commit reserves are advisory because paging and background use vary.
    reserve = dict(available_ram_bytes=3 * 1024**3, available_commit_bytes=5 * 1024**3)
    reserve_warnings = [dict(resource=key, available_bytes=sample[key], reference_bytes=threshold)
                        for key, threshold in reserve.items() if sample[key] < threshold]
    require(torch.cuda.is_available(), 'CUDA is unavailable')
    free, total = torch.cuda.mem_get_info()
    require(free >= 2 * 1024**3, 'Insufficient free CUDA memory for the measured512/batch4 workload')
    return dict(status='PASS_WITH_MEMORY_ADVISORY' if reserve_warnings else 'PASS',
                memory=sample, advisory_reserves=reserve, reserve_warnings=reserve_warnings,
                CUDA_free_bytes=free, CUDA_total_bytes=total, training_started=False,
                caveat='Point-in-time reserve check; background processes and later allocations can change availability')


def execute(config):
    cfg = Munch.fromDict(config)
    pre = preflight(cfg)
    started = time.perf_counter()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = initialized_model(cfg)
    contract, fit, val = frozen_loaders(cfg)
    cfg['quality']['training_gate'] = 'explicit_training_authorization'
    trainer = FullTrainer(model, cfg, contract, fit, val, 'cuda')
    result = trainer.train()
    verify_runtime_sources(cfg)
    record = completed_run(cfg.save_dir, require_summary=False)
    result.update(status='NORMAL_COMPLETION', normal_exit=0,
        elapsed_seconds=time.perf_counter() - started, resources=trainer.resources.summary(),
        best_epoch=record['best_epoch'], best_validation_F1=record['best_validation_F1'],
        checkpoint_hashes={'last': record['final_sha256'], 'best': record['best_sha256']},
        preflight=pre, full_training=True, model_test_inference=False)
    atomic_json(Path(cfg.save_dir) / 'training_summary.json', result)
    completed_run(cfg.save_dir)
    return result

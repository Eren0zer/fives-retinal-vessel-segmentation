"""Fresh-start architecture training; use the frozen quality loop and commit machinery."""
import hashlib
import random
import time
from pathlib import Path
import numpy as np
import torch
from munch import Munch
from research.final_eval_v1.common import require, read, write, sha
from research.quality_conditioning_v1.integration_v1.contract import verify_contract, verify_initialization
from research.quality_conditioning_v1.integration_v1.data_adapter import frozen_loaders
from research.quality_conditioning_v1.integration_v1.losses import QualityObjective
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe, windows_memory_sample
from research.quality_conditioning_v1.integration_v1.trainer_adapter import QualityTrainer
from research.quality_conditioning_v1.full_v1.statistics import quality_diagnostics
from benchmark.trainer import Trainer
from utils.training_state import atomic_json
from .contract import (ROOT, HERE, ARMS, verify_configuration, verify_runtime_sources,
                       require_readiness)
from .model import QualityUnetPlusPlus
from .lineage import completed_run


def initialized_model(cfg):
    receipt=cfg['quality']['initialization']
    verify_initialization(receipt)
    model=QualityUnetPlusPlus(cfg['quality']['arm'])
    model.model.encoder.load_state_dict(torch.load(receipt['path'],map_location='cpu',weights_only=True),strict=True)
    model.initialization_sha256=receipt['sha256']
    digest=hashlib.sha256()
    for key,value in model.model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    model.base_initialization_sha256=digest.hexdigest()
    model.post_initialization_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return model


class ArchitectureTrainer(QualityTrainer):
    def __init__(self,model,cfg,contract,train_loader,val_loader,device,resume=None):
        verify_runtime_sources(cfg)
        if cfg['quality']['execution_kind']=='synthetic':
            super().__init__(model,cfg,contract,train_loader,val_loader,device,resume)
            return
        require(resume is None, 'Only fresh starts are supported')
        verify_configuration(cfg,authorized=True)
        verify_contract(cfg,contract)
        require(str(device)=='cuda' and model.arm==cfg['quality']['arm'] and
                model.architecture=='UnetPlusPlus' and
                getattr(model,'initialization_sha256',None)==cfg['quality']['initialization']['sha256'],
                'Expected verified offline CUDA U-Net++ model')
        require(len(train_loader)==120 and len(val_loader)==30, 'Loader budget differs')
        self.resources=ResourceProbe()
        self.quality_contract=contract
        self.objective=QualityObjective(cfg['quality']['positive_weights']).to(device)
        Trainer.__init__(self,model,cfg,self.objective,train_loader,val_loader,device)

    def _train_epoch(self,epoch):
        verify_runtime_sources(self.CFG)
        return super()._train_epoch(epoch)

    def _valid_epoch(self,epoch):
        logits,targets=[],[]
        def capture(module,inputs,output):
            model_output,_,target=inputs
            if model_output.quality_logits is not None:
                logits.append(model_output.quality_logits.detach().float().cpu().numpy())
                targets.append(target.detach().cpu().numpy())
        handle=self.objective.register_forward_hook(capture)
        try:
            result=super()._valid_epoch(epoch)
        finally:
            handle.remove()
        if logits:
            result.update(quality_diagnostics(np.concatenate(logits),np.concatenate(targets)))
        verify_runtime_sources(self.CFG)
        return result


def preflight(cfg):
    verify_configuration(cfg)
    require_readiness(cfg['quality']['architecture_kind'])
    require(not Path(cfg['save_dir']).exists(), 'Destination already exists')
    require(torch.cuda.is_available(), 'CUDA unavailable')
    free,total=torch.cuda.mem_get_info()
    require(free>=2*1024**3, 'Insufficient free CUDA memory before resource pilot')
    sample=windows_memory_sample()
    reserve={'available_ram_bytes':3*1024**3,'available_commit_bytes':5*1024**3}
    warnings=[dict(resource=k,available_bytes=sample[k],reference_bytes=v) for k,v in reserve.items() if sample[k]<v]
    return dict(status='PASS_WITH_MEMORY_ADVISORY' if warnings else 'PASS',memory=sample,
        reserve_warnings=warnings,CUDA_free_bytes=free,CUDA_total_bytes=total,
        caveat='Point-in-time check; actual512/batch4 feasibility requires both measured pilots')


def execute(config):
    cfg=Munch.fromDict(config)
    pre=preflight(cfg)
    started=time.perf_counter()
    random.seed(cfg.seed);np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    model=initialized_model(cfg)
    base_hash=model.base_initialization_sha256
    rng_hash=model.post_initialization_rng_sha256
    contract,fit,val=frozen_loaders(cfg)
    cfg.quality.training_gate='explicit_training_authorization'
    trainer=ArchitectureTrainer(model,cfg,contract,fit,val,'cuda')
    result=trainer.train()
    verify_runtime_sources(cfg)
    record=completed_run(cfg.save_dir,require_summary=False)
    result.update(status='NORMAL_COMPLETION',normal_exit=0,architecture='UnetPlusPlus',
        elapsed_seconds=time.perf_counter()-started,resources=trainer.resources.summary(),
        best_epoch=record['best_epoch'],best_validation_F1=record['best_validation_F1'],
        checkpoint_hashes={'last':record['final_sha256'],'best':record['best_sha256']},
        base_initialization_sha256=base_hash,post_initialization_rng_sha256=rng_hash,
        preflight=pre,full_training=cfg.quality.architecture_kind=='full',
        technical_pilot=cfg.quality.architecture_kind=='pilot',model_test_inference=False)
    atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
    completed_run(cfg.save_dir)
    return result


def resource_readiness():
    from .contract import PILOTS, execution_sources
    require(not (HERE/'RESOURCE_READINESS.json').exists(), 'Resource readiness already exists')
    records=[completed_run(PILOTS/a/'seed23') for a in ARMS]
    summaries=[read(Path(r['run'])/'training_summary.json') for r in records]
    require(records[0]['traces']==records[1]['traces'] and len(records[0]['traces'])==2,
            'Pilot data/geometry is not matched')
    for key in ('base_initialization_sha256','post_initialization_rng_sha256'):
        require(summaries[0][key]==summaries[1][key], 'Pilot initialization/RNG differs')
    require(all(s['technical_pilot'] and not s['full_training'] and
                s['optimizer_step_totals']['attempts']==240 and s['last_epoch']==2 for s in summaries),
            'Pilot completion/counters differ')
    evidence={str(Path(r['run'])/'training_summary.json'):sha(Path(r['run'])/'training_summary.json') for r in records}
    report=dict(status='PASS',source_files=execution_sources(),evidence_files=evidence,
        image_size=512,batch_size=4,num_workers=2,AMP=True,pilot_epochs_per_arm=2,
        arms={a:dict(resources=s['resources'],elapsed_seconds=s['elapsed_seconds'],
                    optimizer_totals=s['optimizer_step_totals'],run=r['run'])
              for a,s,r in zip(ARMS,summaries,records)},
        initialization_and_rng_pairing='PASS',sampling_and_geometry_pairing='PASS',
        scientific_method_selection=False,full_training_started=False,
        limits='Two-epoch resource observation, not a guarantee against later external RAM/disk changes')
    write(HERE/'RESOURCE_READINESS.json',report)
    return report

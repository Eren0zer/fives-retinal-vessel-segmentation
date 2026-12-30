"""Private Trainer/state namespaces extend provenance, not optimization/selection math."""
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark'))
sys.path.insert(0,str(ROOT/'research/e_fov_v3_qc'))

import torch
from torch.utils.data import DataLoader
from utils import run_safety
from utils import training_state as base_states
from datasets.utils import fives_loader
from sampling import EpochDrawSampler,require,sha_file,plan_summary
from data import BatchAuditLoader,FactorialDataset


def verify_sources(cfg):
    if cfg['dataset']['type']=='SYNTHETIC':return
    require(cfg.get('e_runtime_sources') and cfg.get('e_protocol_file'),'Missing E source/protocol contract')
    require(sha_file(cfg['e_protocol_file'])==cfg['e_protocol_sha256'],'Frozen E protocol changed')
    for relative,expected in cfg['e_runtime_sources'].items():
        path=ROOT/relative
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink() and sha_file(path)==expected,
                f'E runtime source changed: {relative}')


def validate_history(run_dir,history,epoch,metadata,weights_sha):
    require([r['summary']['epoch'] for r in history]==list(range(1,epoch+1)),'Incomplete committed E audit history')
    for item in history:
        relative=Path(item['file']);path=Path(run_dir)/relative
        require(len(relative.parts)==2 and relative.parts[0]=='e_audits' and
                path.resolve().is_relative_to(Path(run_dir).resolve()) and not path.is_symlink(),
                'Invalid E audit reference')
        require(sha_file(path)==item['sha256'],'Committed E audit changed')
        with gzip.open(path,'rt',encoding='utf-8') as stream:payload=json.load(stream)
        require(payload['summary']==item['summary'] and
                plan_summary(payload['sampler'],metadata,payload['delivered'],weights_sha)==item['summary'],
                'Committed E draw log/summary differs')


def resume_extension(cfg,pointer_path,metadata,weights_sha):
    if pointer_path is None:return 1,[]
    run_safety.check_training_request(cfg,resume=pointer_path)
    pointer=json.loads(Path(pointer_path).read_text(encoding='utf-8'))
    checkpoint=Path(cfg.save_dir)/cfg.dataset['type']/cfg.loss['type']
    path=base_states.reference_path(checkpoint,pointer['last'])
    require(sha_file(path)==pointer['last']['sha256'],'Resume payload changed')
    state=torch.load(path,map_location='cpu',weights_only=False)
    extra=state['loaders']['train']
    require(extra.get('e_extension_version')=='E_epoch_audit_v1','Missing E-specific committed resume state')
    epoch=pointer['last']['epoch'];next_epoch=extra['signature']['e_next_epoch']
    require(next_epoch==epoch+1,'E sampler next epoch differs from commit')
    history=extra['e_audit_history'];validate_history(cfg.save_dir,history,epoch,metadata,weights_sha)
    return next_epoch,history


def build_loaders(cfg,images,masks,references,fit_indices,metadata,weights,descriptor,
                  fov_refs=None,fov_root=None,resume=None):
    require(not cfg.get('quality_weight') and not cfg.get('quality_aug'),'Legacy E switches must stay disabled')
    next_epoch,history=resume_extension(cfg,resume,metadata,descriptor['weights_sha256'])
    dataset=FactorialDataset(cfg,images,masks,references,fov_refs,fov_root)
    # Original loader establishes split/data identity, val-mode copy, seeds and defaults.
    original_train,val_loader=fives_loader(dataset,cfg)
    sampler=EpochDrawSampler(fit_indices,weights,metadata,cfg.e_sampling,cfg.seed,next_epoch)
    train=DataLoader(dataset,batch_size=cfg.batch_size,sampler=sampler,drop_last=True,
        num_workers=cfg.num_workers,pin_memory=original_train.pin_memory,generator=original_train.generator,
        multiprocessing_context=original_train.multiprocessing_context)
    return BatchAuditLoader(train,cfg.save_dir,descriptor['weights_sha256'],history),val_loader


def load_private(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def trainer_components():
    states=load_private(ROOT/'benchmark/utils/training_state.py','_e_factorial_private_states')
    original_loader_state=states.loader_state;original_sync=states.sync_exports

    def loader_state(loader):
        if not isinstance(loader,BatchAuditLoader):return original_loader_state(loader)
        attrs=('persistent_workers','worker_init_fn','generator','dataset','batch_size','drop_last',
               'num_workers','prefetch_factor','pin_memory','multiprocessing_context')
        facade=SimpleNamespace(**{key:getattr(loader,key) for key in attrs},sampler=loader.sampler.base)
        result=original_loader_state(facade)
        result['signature'].update(e_extension_version='E_epoch_audit_v1',e_next_epoch=loader.sampler.next_epoch,
                                   e_policy=loader.sampler.policy,e_weights_sha256=loader.weights_sha)
        result.update(e_extension_version='E_epoch_audit_v1',e_audit_history=copy.deepcopy(loader.audit_history))
        return result

    def sync_exports(trainer,pointer):
        original_sync(trainer,pointer)
        history=trainer.train_loader.audit_history
        require(len(history)==pointer['last']['epoch'],'E audit not aligned with committed epoch')
        rows=[r['summary'] for r in history];path=Path(trainer.CFG.save_dir)/'e_sampling.csv'
        states.check_metrics_export(path,rows)
        data=states.history_bytes(rows)
        if data is not None and (not path.exists() or path.read_bytes()!=data):
            states.atomic_write(path,lambda stream:stream.write(data))

    states.loader_state=loader_state;states.sync_exports=sync_exports
    module=load_private(ROOT/'benchmark/trainer.py','_e_factorial_private_trainer')
    commit=states.commit_epoch

    def commit_epoch(trainer,epoch,improved):
        verify_sources(trainer.CFG)
        history=trainer.train_loader.audit_history
        require(len(history)==epoch and history[-1]['summary']['draws']==len(trainer.train_loader.sampler),
                'E delivered draw log incomplete')
        require(sha_file(Path(trainer.CFG.save_dir)/history[-1]['file'])==history[-1]['sha256'],
                'New E audit changed before commit')
        return commit(trainer,epoch,improved)

    module.commit_epoch=commit_epoch;module.restore_training=states.restore_training
    return module,states

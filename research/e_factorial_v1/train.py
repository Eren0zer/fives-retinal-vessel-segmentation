"""Prospective E entry: read-only preflight by default; explicit long-run flag required."""
import argparse
import json
from pathlib import Path
import sys
import time
import uuid

from munch import Munch
from ruamel.yaml import YAML
import torch

import contract
import runtime
from sampling import require,sha_file

ROOT=contract.ROOT


def source_snapshot(trainer,resume):
    run=Path(trainer.CFG.save_dir);folder=run/'e_source_snapshot'
    files={**trainer.run_identity['source_sha256'],**trainer.CFG.e_runtime_sources}
    files[Path(trainer.CFG.e_protocol_file).relative_to(ROOT).as_posix()]=trainer.CFG.e_protocol_sha256
    if resume:
        require(folder.is_dir(),'Missing genuine E source snapshot')
        require(all(sha_file(folder/p)==h for p,h in files.items()),'E archived source snapshot changed')
        return
    folder.mkdir(exist_ok=False)
    for relative,expected in files.items():
        source=ROOT/relative;dest=folder/relative
        require(source.resolve().is_relative_to(ROOT) and sha_file(source)==expected,'E source changed before snapshot')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as incoming,dest.open('xb') as outgoing:outgoing.write(incoming.read())
        require(sha_file(dest)==expected,'E source snapshot mismatch')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check-only',action='store_true')
    group.add_argument('--start-training70',action='store_true')
    parser.add_argument('--resume',type=Path,help='Actual committed E resume.json; with --start-training70 to execute')
    args=parser.parse_args(argv)
    with args.config.open(encoding='utf-8') as stream:cfg=Munch(YAML(typ='safe').load(stream))
    inputs=contract.preflight(cfg,resume=args.resume)
    require(torch.cuda.is_available(),'CUDA unavailable; full E training must not fall back to CPU')
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch={torch.__version__}',flush=True)
    if not args.start_training70:
        print('E PREPARATION CHECK ONLY: no model, iterator, run/config creation or training.',flush=True)
        return 0
    runtime.verify_sources(cfg)
    config_path=args.config.resolve()
    if args.resume is None:
        require(cfg.e_training_gate=='preparation_only','Use a new prepared E config, not an existing training config')
        config_path=ROOT/'configs/frozen/E_factorial_v1'/f'{cfg.e_arm}_seed{cfg.seed}.yaml'
        require(not config_path.exists(),'E training config exists; no overwrite/restart')
        config_path.parent.mkdir(exist_ok=True)
        cfg.e_training_gate='explicit_training_authorization'
        with config_path.open('x',encoding='utf-8') as stream:YAML().dump(dict(cfg),stream)
    else:require(cfg.e_training_gate=='explicit_training_authorization','Cannot resume an unstarted E config')
    # Everything below this point is a separately authorized full training action.
    from utils.helpers import seed_torch,get_instance
    import networks
    from utils import losses
    seed_torch(cfg.seed)
    module,_=runtime.trainer_components()
    train_loader,val_loader=runtime.build_loaders(cfg,**inputs,resume=args.resume)
    model=get_instance(networks,'model',cfg);loss=get_instance(losses,'loss',cfg)
    torch.cuda.reset_peak_memory_stats();start=time.time()
    trainer=module.Trainer(model,cfg,loss,train_loader,val_loader,'cuda',resume=args.resume)
    try:source_snapshot(trainer,args.resume)
    except BaseException:
        trainer.optimizer_counters.close();trainer.writer.close();trainer.run_lock.close();raise
    session=trainer.train();seconds=time.time()-start
    summary=dict(config=str(config_path),epochs=cfg.epochs,total_seconds=round(seconds,1),
        seconds_per_epoch=round(seconds/session['session_epochs'],1),device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),max_allocated_GB=round(torch.cuda.max_memory_allocated()/1e9,3),
        max_reserved_GB=round(torch.cuda.max_memory_reserved()/1e9,3),
        optimizer_step_totals=session['optimizer_step_totals'],e_protocol_sha256=cfg.e_protocol_sha256,
        e_sampling_epochs=len(train_loader.audit_history),official_test_or_TTA=False)
    name='pilot_summary.json'
    if args.resume:
        name=f'resume_session_{uuid.uuid4().hex}.json';summary.update(session,resumed_from=str(args.resume),
            timing_scope='This resumed session only; no historical time reconstruction')
    with (Path(cfg.save_dir)/name).open('x',encoding='utf-8') as stream:json.dump(summary,stream,indent=2)
    print(json.dumps(summary,indent=2),flush=True)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'E RUN STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

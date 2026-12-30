"""Matched 70-epoch section study; explicit notice, immutable journals, explicit resume."""
from pathlib import Path
import sys,json,random,time,gc,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import object_hash,canonical_config,commit_epoch,atomic_json
from research.branch_interval_full_v2.training import FullTrainer,initialized_model,verify_files
from research.cross_section_preflight_v1_2026_12_02.objective import SectionObjective,ARMS
from research.cross_section_training_v1.data import loaders
from research.branch_interval_v1.cache import sha,read
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
OPS=ROOT/"operations/cross_section_training_v1_2026-12-02"
SCOPE="three-section-arms-three-seeds70epochs"
RUN_NAMES={"section_bce":"bce","section_mass":"mass","section_cumulative":"cum"}

def require(ok,text):
    if not ok:raise ValueError(text)

def verify_notice(path):
    p=Path(path).resolve()
    require(p.is_relative_to(OPS.resolve()) and p.is_file(),"Missing section study execution notice")
    n=read(p)
    require(n.get("scope")==SCOPE and n.get("user_notified") is True and n.get("user_continuous_run_authorized") is True,"Wrong section study notice scope")
    return dict(path=str(p),sha256=sha(p))

class SectionTrainer(FullTrainer):
    def __init__(self,model,cfg,contract,fit,val,device,resume=None):
        require(cfg.branch.execution_gate=="notified_execution","Section training notice required")
        require(verify_notice(cfg.branch.notice["path"])==dict(cfg.branch.notice),"Notice binding changed")
        verify_files(cfg.branch.sources)
        self.contract=contract
        self.objective=SectionObjective(cfg.branch.arm,cfg.branch.coefficient).to(device)
        self.config_binding=object_hash(canonical_config(cfg))
        Trainer.__init__(self,model,cfg,self.objective,fit,val,device,resume=resume)
        self.resources=ResourceProbe()
    # Both epoch implementations are the audited FullTrainer / BranchTrainer methods.
    # Only the range includes start_epoch, enabling explicit committed-epoch restore.
    def train(self,stop_after_epoch=None):
        end=self.CFG.epochs if stop_after_epoch is None else stop_after_epoch
        try:
            require(stop_after_epoch is None or self.CFG.dataset["type"]=="SYNTHETIC","Short boundary stop is synthetic-only")
            require(self.start_epoch<=end<=self.CFG.epochs,"Invalid committed boundary range")
            for epoch in range(self.start_epoch,end+1):
                self._verify()
                self.optimizer_counters.begin_epoch(epoch,len(self.train_loader))
                train=self._train_epoch(epoch)
                self.optimizer_counters.finish_epoch()
                metrics=self._valid_epoch(epoch)
                require(all(np.isfinite(v) for v in metrics.values()),"Nonfinite validation metric")
                self.metrics_history.append(dict(epoch=epoch,**metrics,**train))
                improved=metrics["F1"]>self.best_f1
                if improved:self.best_f1=float(metrics["F1"]);self.best_epoch=epoch
                self._verify();commit_epoch(self,epoch,improved)
            return dict(first_epoch=self.start_epoch,last_epoch=self.last_epoch,best_epoch=self.best_epoch,best_validation_F1=self.best_f1,
              optimizer_totals=dict(self.optimizer_counters.totals),resources=self.resources.summary(),
              traces=[{k:r[k] for k in ("epoch","draws","draw_order_sha256","geometry_sha256")} for r in self.metrics_history])
        finally:
            try:self.writer.flush();self.writer.close()
            finally:self.optimizer_counters.close();self.run_lock.close()

def load_prepared(path):
    p=Path(path).resolve();matrix=read(HERE/"prepared/MATRIX.json")
    found=[r for r in matrix["records"] if r["config"]==str(p)]
    require(len(found)==1 and sha(p)==found[0]["sha256"],"Unprepared or changed configuration")
    verify_files(matrix["sources"]);cfg=read(p)
    require(cfg["branch"]["execution_gate"]=="preparation_only","Prepared execution gate differs")
    return cfg

def preflight(cfg,resume=None):
    require(cfg["seed"] in (23,42,7) and cfg["epochs"]==70 and cfg["branch"]["arm"] in ARMS,"Study matrix differs")
    require(cfg["branch"]["coefficient"]==.005 and cfg["size"]==512 and cfg["batch_size"]==4 and cfg["num_workers"]==2,"Section coefficient/data budget differs")
    require(cfg["optimizer"]==dict(type="Adam",args=dict(lr=.0001,weight_decay=.00001)) and cfg["lr_scheduler"]==dict(type="CosineAnnealingLR",args=dict(T_max=70)),"Optimizer/scheduler differs")
    ready=read(HERE/"READINESS.json");require(ready["status"]=="READY_PENDING_LONG_RUN_NOTICE","Training integration not ready")
    verify_files(ready["evidence_files"]);verify_files(cfg["branch"]["sources"])
    run=Path(cfg["save_dir"]).resolve()
    expected=(ROOT/"runs/xsec_v1"/RUN_NAMES[cfg["branch"]["arm"]]/f"seed{cfg['seed']}").resolve()
    require(run==expected,"Unexpected run destination")
    temporary=run/"FIVES/BranchObjective/resume_states"/(".epoch-70-"+"0"*32+".pth."+"0"*32+".tmp")
    require(len(str(temporary))<250,"Windows checkpoint path too long")
    if resume is None:require(not run.exists(),"Existing run refused; explicit committed resume is separate")
    else:
        from utils.run_safety import check_training_request
        check_training_request(cfg,resume=resume)
    require(shutil.disk_usage(ROOT).free>=18*1024**3,"Insufficient disk margin for nine-run study")
    require(torch.cuda.is_available(),"CUDA unavailable")
    free,total=torch.cuda.mem_get_info();mem=windows_memory_sample()
    require(free>=3*1024**3 and mem["available_ram_bytes"]>=2*1024**3 and mem["available_commit_bytes"]>=3*1024**3,"Insufficient GPU/RAM/commit margin")
    return dict(status="PASS",memory=mem,free_cuda_bytes=free,total_cuda_bytes=total)

def execute(path,notice,resume=None):
    cfg=Munch.fromDict(load_prepared(path));binding=verify_notice(notice)
    cfg.branch.execution_gate="notified_execution";cfg.branch.notice=binding
    checks=preflight(cfg,resume)
    random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    started=time.monotonic();model,initial,rng=initialized_model(cfg)
    contract,fit,val=loaders(cfg)
    trainer=SectionTrainer(model,cfg,contract,fit,val,"cuda",resume=resume)
    result=trainer.train();pointer=read(Path(trainer.checkpoint_dir)/"resume.json");totals=result["optimizer_totals"]
    require(pointer["last"]["epoch"]==70 and totals["attempts"]==8400 and totals["successful_updates"]+totals["amp_skipped"]==8400,"Incomplete study budget")
    result.update(status="NORMAL_COMPLETION",normal_exit=0,full70epoch=True,official_test_run=False,HRF_run=False,TTA=False,
      elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,preflight=checks,
      checkpoint_pointer=pointer,best_sha256=pointer["best"]["sha256"],final_sha256=pointer["last"]["sha256"],
      paired_archived_control=cfg.branch.baseline_run,arm=cfg.branch.arm,coefficient=.005,
      resumed_from=str(resume) if resume else None,validation_extra_policy="zero; unchanged base loss and legacy F1 selection",
      scope="Exploratory task-specific objective; no established novelty or benefit")
    atomic_json(Path(cfg.save_dir)/"training_summary.json",result)
    del trainer,model,fit,val;gc.collect();torch.cuda.empty_cache()
    return result

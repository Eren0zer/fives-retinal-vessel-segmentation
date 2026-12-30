"""Matched plain U-Net++ runs with isolated, order-invariant macro-Dice selection."""
from pathlib import Path
import json,time,random,hashlib,gc,shutil,math
import numpy as np,torch
from munch import Munch
from research.normalization_selection_v1.common import ROOT,HERE,ART,OPS,read,sha,verify_cfg,verify_files
from research.normalization_selection_v1.base_trainer import Trainer
from research.normalization_selection_v1.state import commit_epoch,atomic_json,canonical_config,object_hash
from research.normalization_selection_v1.data import loaders
from research.normalization_selection_v1.metrics import image_metrics,summarize,order_hash
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.integration_v1.trainer_adapter import QualityTrainer
from research.quality_conditioning_v1.integration_v1.losses import QualityObjective
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample

class NormalizationTrainer(Trainer):
    def __init__(self,model,cfg,contract,fit,val,device,resume=None):
        verify_cfg(cfg)
        if cfg.study.kind=='synthetic' and (str(device)!='cpu' or cfg.amp or cfg.epochs>3 or cfg.size>64):raise ValueError('Synthetic runtime exceeds fixture scope')
        self.quality_contract=contract;self.resources=None;self.epoch_timings=[]
        self.objective=QualityObjective(cfg.study.positive_weights).to(device)
        self.config_binding=object_hash(canonical_config(cfg))
        super().__init__(model,cfg,self.objective,fit,val,device,resume=resume)
        if str(device)=='cuda':self.resources=ResourceProbe()
    def _train_epoch(self,epoch):
        result=QualityTrainer._train_epoch(self,epoch)
        if self.CFG.study.kind!='synthetic':
            old=self.CFG.study.baseline_traces[epoch-1]
            if any(result[k]!=old[k] for k in ('draws','draw_order_sha256','geometry_sha256')):raise ValueError('Archived fit draw/geometry trace differs')
        return result
    def _verify(self):
        if object_hash(canonical_config(self.CFG))!=self.config_binding:raise ValueError('Runtime study config changed')
        verify_files(self.CFG.study.sources)
    def _valid_epoch(self,epoch):
        self.model.eval();self.val_loader.sampler.generator.manual_seed(56)
        images=[];delivered=[];batch_f1=[];losses=[]
        with torch.no_grad():
            for batch in self.val_loader:
                x=batch['image'].to(self.device);y=batch['mask'].to(self.device);q=batch['quality'].to(self.device)
                with torch.autocast(device_type=self.device.type,enabled=self.CFG.amp):
                    output=self.model.forward_with_quality(x);parts=self.objective(output,y,q)
                losses.append(float(parts.segmentation));p=output.segmentation_logits.sigmoid()>=.5;g=y>=.5
                tp=(p&g).sum((1,2,3)).cpu().tolist();fp=(p&~g).sum((1,2,3)).cpu().tolist();fn=(~p&g).sum((1,2,3)).cpu().tolist()
                a,b,c=sum(tp),sum(fp),sum(fn);batch_f1.append(round(2*a/(2*a+b+c),4) if 2*a+b+c else 1.)
                for i,name in enumerate(batch['file']):
                    delivered.append(name);images.append(image_metrics(name,tp[i],fp[i],fn[i],bool(batch['quality'][i].any())))
                if self.resources:self.resources.observe()
        expected=list(self.quality_contract.val_names)
        perm=torch.randperm(len(expected),generator=torch.Generator().manual_seed(56)).tolist()
        if delivered!=[expected[i] for i in perm]:raise ValueError('Validation order changed or membership incomplete')
        result=summarize(images)
        result.update(F1=round(math.fsum(batch_f1)/len(batch_f1),4),val_loss=math.fsum(losses)/len(losses),validation_order_sha256=order_hash(delivered),validation_images=len(images))
        if not all(math.isfinite(v) for v in result.values() if isinstance(v,(float,int))):raise FloatingPointError('Nonfinite validation value')
        return result
    def train(self,stop_after_epoch=None):
        end=self.CFG.epochs if stop_after_epoch is None else stop_after_epoch
        if stop_after_epoch is not None and self.CFG.study.kind!='synthetic':raise ValueError('Boundary stop is synthetic only')
        try:
            if not self.start_epoch<=end<=self.CFG.epochs:raise ValueError('Invalid training boundary')
            for epoch in range(self.start_epoch,end+1):
                epoch_began=time.monotonic();self._verify();lr=self.optimizer.param_groups[0]['lr'];self.optimizer_counters.begin_epoch(epoch,len(self.train_loader))
                train=self._train_epoch(epoch);counts=self.optimizer_counters.finish_epoch();valid=self._valid_epoch(epoch)
                row=dict(epoch=epoch,**valid,**train,learning_rate_used=lr);self.metrics_history.append(row)
                improved=valid['macro_dice']>self.best_score
                if improved:self.best_score=valid['macro_dice'];self.best_epoch=epoch
                self._verify();commit_epoch(self,epoch,improved);self.epoch_timings.append(time.monotonic()-epoch_began)
                print(json.dumps(dict(epoch=epoch,macro_dice=valid['macro_dice'],bad_macro_dice=valid.get('bad_macro_dice'),best_epoch=self.best_epoch,attempts=counts['attempts'])),flush=True)
            return dict(first_epoch=self.start_epoch,last_epoch=self.last_epoch,best_epoch=self.best_epoch,best_validation_macro_dice=self.best_score,optimizer_totals=dict(self.optimizer_counters.totals),epoch_seconds=list(self.epoch_timings))
        finally:
            try:self.writer.flush();self.writer.close()
            finally:self.optimizer_counters.close();self.run_lock.close()

def initial_model(cfg):
    random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
    receipt=cfg.study.initialization
    if sha(receipt.path)!=receipt.sha256:raise ValueError('Offline initialization changed')
    model=QualityUnetPlusPlus('A2');model.model.encoder.load_state_dict(torch.load(receipt.path,map_location='cpu',weights_only=True),strict=True)
    h=hashlib.sha256()
    for k,v in model.model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    initial=h.hexdigest();rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    if initial!=cfg.study.expected_initialization or rng!=cfg.study.expected_rng:raise ValueError('Archived initialization/RNG differs')
    return model,initial,rng

def preflight(cfg,resume=None):
    verify_cfg(cfg)
    if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    if resume is None and Path(cfg.save_dir).exists():raise FileExistsError('Study destination already exists')
    mem=windows_memory_sample();free,total=torch.cuda.mem_get_info()
    if free<3*2**30 or mem['available_ram_bytes']<2*2**30 or mem['available_commit_bytes']<3*2**30:raise ValueError('Insufficient memory margin')
    if shutil.disk_usage(ROOT).free<12*2**30:raise ValueError('Insufficient disk margin')
    return dict(memory=mem,free_cuda_bytes=free,total_cuda_bytes=total)

def execute(config_path,notice=None,resume=None):
    matrix=read(HERE/'prepared/MATRIX.json');p=Path(config_path).resolve()
    matches=[r for r in matrix['records'] if r['config']==str(p) and r['sha256']==sha(p)]
    if len(matches)!=1:raise ValueError('Unprepared or changed study config')
    cfg=Munch.fromDict(read(p));verify_cfg(cfg)
    if cfg.study.plan_sha256!=matrix['plan_sha256'] or sha(HERE/'PLAN.json')!=matrix['plan_sha256']:raise ValueError('Study plan changed')
    if cfg.study.kind=='full':
        if notice is None:raise ValueError('Long-run notice required')
        if Path(notice).resolve().parent!=OPS.resolve():raise ValueError('Notice outside study operations')
        n=read(notice)
        ready=read(ART/'RESOURCE_READINESS.json')
        if ready['status']!='PASS' or n.get('matrix_sha256')!=sha(HERE/'prepared/MATRIX.json'):raise ValueError('Missing readiness or notice binding')
        if not n.get('user_notified') or not n.get('six_run_comparison_authorized') or n.get('scope')!='normalization_selection_v1_6x70':raise ValueError('Notice scope differs')
        cfg.study.notice=dict(path=str(Path(notice).resolve()),sha256=sha(notice))
    cfg.study.gate='explicit_training_authorization';checks=preflight(cfg,resume)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    began=time.monotonic();model,init,rng=initial_model(cfg);contract,fit,val=loaders(cfg)
    trainer=NormalizationTrainer(model,cfg,contract,fit,val,'cuda',resume=resume);result=trainer.train()
    pointer=read(Path(trainer.checkpoint_dir)/'resume.json');expected=cfg.epochs*120
    if result['last_epoch']!=cfg.epochs or result['optimizer_totals']['attempts']!=expected:raise ValueError('Incomplete study run')
    best=next(r for r in trainer.metrics_history if r['epoch']==trainer.best_epoch)
    atomic_json(Path(cfg.save_dir)/'selected_validation.json',dict(epoch=trainer.best_epoch,macro_dice=trainer.best_score,images=json.loads(best['validation_per_image_json'])))
    result.update(status='NORMAL_COMPLETION',normal_exit=0,arm=cfg.study.arm,seed=cfg.seed,execution_kind=cfg.study.kind,selection='unrounded per-image validation macro Dice',
        elapsed_seconds=time.monotonic()-began,initialization_sha256=init,post_initialization_rng_sha256=rng,preflight=checks,
        resources=trainer.resources.summary(),checkpoint_pointer=pointer,official_test_run=False,HRF_run=False,TTA=False,
        traces=[{k:r[k] for k in ('epoch','draws','draw_order_sha256','geometry_sha256')} for r in trainer.metrics_history])
    atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
    del trainer,model,fit,val;gc.collect();torch.cuda.empty_cache()
    return result

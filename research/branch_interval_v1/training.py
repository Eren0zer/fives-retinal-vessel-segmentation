"""Isolated15-epoch pilot adapter; explicit notice required before execution."""
from pathlib import Path
import sys,json,hashlib,copy,time,random,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import canonical_config,object_hash,commit_epoch,atomic_json
from utils.metrics import get_metrics
from research.branch_interval_v1.objective import ExperimentalObjective
from research.branch_interval_v1.data import loaders
from research.branch_interval_v1.endpoints import topology_endpoints
from research.branch_interval_v1.cache import sha,read
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
ARTIFACT=ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27'
CACHE=ARTIFACT/'path_cache'
ARMS=('baseline','clce','branch_point','branch_interval')

def require(c,t):
 if not c:raise ValueError(t)
def legacy_metrics(logits,target):
 # Preserve historical values whenever defined;close undefined zero-TP cases.
 with np.errstate(divide='ignore',invalid='ignore'):
  values=get_metrics(logits,target,threshold=.5)
 p=(logits.detach().sigmoid().cpu().numpy()>=.5);g=target.detach().cpu().numpy()>=.5
 tp=int((p & g).sum());fp=int((p & ~g).sum());fn=int((~p & g).sum())
 if not np.isfinite(values['pre']) and tp+fp==0:values['pre']=0.
 if not np.isfinite(values['F1']) and tp==0 and tp+fp+fn>0:values['F1']=0.
 require(all(np.isfinite(v) for v in values.values()),'Undefined legacy validation metric outside supported zero-TP case')
 return values
def verify_files(files):
 for p,s in files.items():require(sha(p)==s,'Source/cache changed:'+str(p))
def verify_notice(path):
 path=Path(path).resolve()
 require(path.is_relative_to(ARTIFACT) and path.is_file(),'Long-run notice must exist before execution')
 note=read(path)
 require(note.get('user_notified') is True and note.get('scope')=='four-arm15epoch-seed23-pilot'
   and note.get('message_text') and note.get('created_utc'),'Incomplete long-run notice')
 return {'path':str(path),'sha256':sha(path)}
def load_prepared(path):
 matrix=read(HERE/'prepared/MATRIX.json');path=Path(path).resolve()
 matches=[r for r in matrix['records'] if Path(r['config'])==path]
 require(len(matches)==1 and sha(path)==matches[0]['sha256'],'Unprepared/changed config')
 verify_files(matrix['sources'])
 cfg=read(path)
 require(cfg['branch']['execution_gate']=='preparation_only','Prepared config must not execute by itself')
 return cfg
def preflight(cfg):
 require(cfg['seed']==23 and cfg['epochs']==15 and cfg['lr_scheduler']['args']['T_max']==70,'Pilot budget differs')
 require(cfg['branch']['arm'] in ARMS and cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2,'Pilot identity differs')
 require(cfg['branch']['execution_gate']=='preparation_only' and not Path(cfg['save_dir']).exists(),'Fresh prepared run required')
 verify_files(cfg['branch']['sources'])
 readiness=read(ARTIFACT/'ADAPTER_READINESS.json')
 require(readiness['status']=='PASS' and readiness['long_run_started'] is False,'Adapter readiness missing')
 verify_files(readiness['evidence_files'])
 require(torch.cuda.is_available(),'CUDA unavailable')
 free,total=torch.cuda.mem_get_info();memory=windows_memory_sample()
 require(free>=3*1024**3,'Insufficient free CUDA memory')
 return dict(status='PASS',memory=memory,free_cuda_bytes=free,total_cuda_bytes=total,notice_pending=True,
   memory_advisory=memory['available_ram_bytes']<3*1024**3 or memory['available_commit_bytes']<5*1024**3)

def initialized_model(cfg):
 torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 model=QualityUnetPlusPlus('A2');init=cfg.branch.initialization
 require(sha(init.path)==init.sha256,'Offline initialization changed')
 model.model.encoder.load_state_dict(torch.load(init.path,map_location='cpu',weights_only=True),strict=True)
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return model,h.hexdigest(),hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()

class BranchTrainer(Trainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution' and cfg.branch.notice,'Long-run notice missing')
  require(verify_notice(cfg.branch.notice.path)==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract;self.objective=ExperimentalObjective(cfg.branch.arm,cfg.branch.coefficient).to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  super().__init__(model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()
 def _verify(self):
  require(object_hash(canonical_config(self.CFG))==self.config_binding,'Runtime config changed')
  verify_files(self.CFG.branch.sources)
 def _train_epoch(self,epoch):
  self.model.train();audit=BatchAudit(self.contract.fit_names)
  totals=np.zeros(3,dtype=float)
  for batch in self.train_loader:
   audit.add(batch)
   x=batch['image'].to(self.device);y=batch['mask'].to(self.device);paths=batch['paths'].to(self.device)
   self.optimizer.zero_grad()
   with torch.autocast(device_type=self.device.type,enabled=self.CFG.amp):
    z=self.model(x);parts=self.objective(z,y,paths)
   require(torch.isfinite(parts['total']).item(),'Nonfinite pilot loss')
   if self.CFG.amp:
    self.scaler.scale(parts['total']).backward()
    with self.optimizer_counters.attempt():self.scaler.step(self.optimizer);self.scaler.update()
   else:
    parts['total'].backward()
    with self.optimizer_counters.attempt():self.optimizer.step()
   totals+=np.array([float(parts[k].detach()) for k in ('total','base','extra')])
   self.resources.observe()
  self.lr_scheduler.step()
  return dict(train_loss=totals[0]/len(self.train_loader),train_base_loss=totals[1]/len(self.train_loader),
    train_extra_loss=totals[2]/len(self.train_loader),**audit.finish())
 def _valid_epoch(self,epoch):
  from skimage.morphology import skeletonize
  self.model.eval();self._reset_metrics();losses=np.zeros(3);images=[]
  with torch.no_grad():
   for batch in self.val_loader:
    x=batch['image'].to(self.device);y=batch['mask'].to(self.device)
    with torch.autocast(device_type=self.device.type,enabled=self.CFG.amp):
     z=self.model(x);parts=self.objective(z,y,batch['paths'].to(self.device))
    losses+=np.array([float(parts[k]) for k in ('total','base','extra')])
    self._metrics_update(*legacy_metrics(z,y).values())
    pp=np.rint(z.sigmoid().float().cpu().numpy()[:,0]*255).astype(np.uint8)>=128
    gg=batch['mask'].numpy()[:,0]>.5
    for index,(p,g) in enumerate(zip(pp,gg)):
     tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum())
     ps=skeletonize(p);gs=skeletonize(g)
     cp=(ps&g).sum()/max(1,ps.sum());cr=(gs&p).sum()/max(1,gs.sum())
     images.append(dict(dice=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),
       cldice=2*cp*cr/max(1e-15,cp+cr),bad=bool(batch['quality'][index].any()),
       merge=topology_endpoints(p,g)['fp_component_merge_proxy']))
    self.resources.observe()
  out=dict(self._metrics_ave())
  out.update(val_loss=losses[0]/len(self.val_loader),val_base_loss=losses[1]/len(self.val_loader),
    val_extra_loss=losses[2]/len(self.val_loader))
  for name in ('dice','precision','cldice','merge'):out['image_'+name]=float(np.mean([r[name] for r in images]))
  for name,bad in [('bad',True),('good',False)]:
   selected=[r['dice'] for r in images if r['bad']==bad]
   require(selected,'Missing validation quality group')
   out['image_'+name+'_dice']=float(np.mean(selected))
  return out
 def train(self):
  try:
   for epoch in range(1,self.CFG.epochs+1):
    self._verify();self.optimizer_counters.begin_epoch(epoch,len(self.train_loader))
    train=self._train_epoch(epoch);counts=self.optimizer_counters.finish_epoch()
    metrics=self._valid_epoch(epoch)
    require(all(np.isfinite(v) for v in metrics.values()),'Nonfinite validation metric')
    self.metrics_history.append(dict(epoch=epoch,**metrics,**train))
    improved=metrics['F1']>self.best_f1
    if improved:self.best_f1=float(metrics['F1']);self.best_epoch=epoch
    self._verify();commit_epoch(self,epoch,improved)
   return dict(first_epoch=1,last_epoch=self.last_epoch,best_epoch=self.best_epoch,
      best_validation_F1=self.best_f1,optimizer_totals=dict(self.optimizer_counters.totals),
      resources=self.resources.summary(),traces=[{k:r[k] for k in ('epoch','draws','draw_order_sha256','geometry_sha256')} for r in self.metrics_history])
  finally:
   try:self.writer.flush();self.writer.close()
   finally:self.optimizer_counters.close();self.run_lock.close()

def execute(config_path,notice):
 cfg=load_prepared(config_path);checks=preflight(cfg);notification=verify_notice(notice)
 cfg=Munch.fromDict(cfg)
 random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 model,initial,rng=initialized_model(cfg)
 contract,fit,val=loaders(cfg,CACHE)
 cfg.branch.execution_gate='notified_execution';cfg.branch.notice=notification
 trainer=BranchTrainer(model,cfg,contract,fit,val,'cuda')
 result=trainer.train()
 pointer=read(Path(trainer.checkpoint_dir)/'resume.json')
 require(pointer['last']['epoch']==15 and result['optimizer_totals']['attempts']==1800,'Incomplete pilot')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,preflight=checks,initialization_sha256=initial,
    post_initialization_rng_sha256=rng,training_kind='exploratory15epoch-pilot',
    full70epoch=False,official_test_run=False,checkpoint_pointer=pointer)
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del trainer,model,fit,val
 gc.collect();torch.cuda.empty_cache()
 return result

def prepare():
 require(not(HERE/'prepared').exists(),'Prepared matrix already exists')
 cfg0=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
 design=read(HERE/'PLAN_EFFECTIVE_v2.json')
 source_files={str(p):sha(p) for p in HERE.glob('*.py')}
 source_files.update(read(ROOT/'operations/architecture_evaluation_v1/MANIFEST.json')['source_files'])
 source_files={p:s for p,s in source_files.items() if not p.lower().endswith('.pth')}
 for p in (CACHE/'paths.npz',CACHE/'MANIFEST.json',HERE/'PLAN_EFFECTIVE_v2.json'):
  source_files[str(p)]=sha(p)
 for path,s in source_files.items():require(sha(path)==s,'Changed preparation source')
 configs=[]
 for arm in ARMS:
  cfg=copy.deepcopy(cfg0);init=cfg.pop('quality')['initialization']
  cfg.update(epochs=15,seeds=[23],save_period=5,loss=dict(type='BranchObjective',args={}),
    save_dir=str(ROOT/'runs/branch_interval_pilot_v1'/arm/'seed23'))
  cfg['branch']=dict(arm=arm,coefficient=design['arms'][arm]['coefficient'],initialization=init,
    execution_gate='preparation_only',cache_directory=str(CACHE),sources=source_files,
    user_notice_required=True,kind='pilot15',window=8,rho=.25)
  require(not Path(cfg['save_dir']).exists(),'Pilot destination exists')
  configs.append((arm,cfg))
 directory=HERE/'prepared';directory.mkdir()
 records=[]
 for arm,cfg in configs:
  p=directory/(arm+'_seed23.json')
  with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
  records.append(dict(arm=arm,config=str(p),sha256=sha(p),run=cfg['save_dir']))
 with (directory/'MATRIX.json').open('x',encoding='utf-8') as f:json.dump(dict(records=records,sources=source_files,training_started=False),f,indent=2)
 return dict(status='PREPARED',arms=4,epochs_per_arm=15,training_started=False)

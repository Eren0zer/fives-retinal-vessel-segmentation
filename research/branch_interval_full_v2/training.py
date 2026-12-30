"""70epoch/three-seed matched comparison,with archived plain controls."""
from pathlib import Path
import sys,json,copy,hashlib,random,gc,shutil,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import object_hash,canonical_config,atomic_json
from research.branch_interval_v1.training import BranchTrainer
from research.branch_interval_v1.data import loaders
from research.branch_interval_v1.cache import read,sha
from research.branch_interval_v1.objective import ExperimentalObjective
from research.branch_interval_full_v2.objective import FullObjective
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/branch_interval_full_v2_2026-11-28'
CACHE=ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27/path_cache'
ARMS=('clce','scnp_joint','branch_point','branch_interval')
SEEDS=(23,42,7)
def require(c,t):
 if not c:raise ValueError(t)
def verify_files(files):
 for p,s in files.items():require(sha(p)==s,'Bound file changed:'+p)
def verify_notice(path):
 p=Path(path).resolve()
 require(p.is_relative_to(OPS) and p.is_file(),'Full-series notice missing')
 r=read(p)
 require(r.get('user_notified') is True and r.get('scope')=='four-new-arms-three-seeds70epochs'
  and r.get('message_text') and r.get('user_continuous_run_authorized') is True,'Wrong notice scope')
 return dict(path=str(p),sha256=sha(p))
def load_prepared(path):
 matrix=read(HERE/'prepared/MATRIX.json');p=Path(path).resolve()
 matched=[r for r in matrix['records'] if r['config']==str(p)]
 require(len(matched)==1 and sha(p)==matched[0]['sha256'],'Unprepared/changed full config')
 verify_files(matrix['sources']);cfg=read(p)
 require(cfg['branch']['execution_gate']=='preparation_only','Config must be preparation-only')
 return cfg
def preflight(cfg):
 require(cfg['epochs']==70 and cfg['seed'] in SEEDS and cfg['branch']['arm'] in ARMS,'Full matrix identity differs')
 require(cfg['lr_scheduler']['args']['T_max']==70 and cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2,'Full protocol differs')
 require(not Path(cfg['save_dir']).exists(),'Fresh full run required')
 verify_files(cfg['branch']['sources'])
 ready=read(HERE/'READINESS.json');require(ready['status']=='PASS','Full readiness missing')
 verify_files(ready['evidence_files'])
 require(shutil.disk_usage(ROOT).free>=24*1024**3,'Less than24GiB reserved disk space')
 require(torch.cuda.is_available(),'CUDA unavailable')
 free,total=torch.cuda.mem_get_info();mem=windows_memory_sample()
 require(free>=3*1024**3,'Less than3GiB free GPU memory')
 require(mem['available_ram_bytes']>=2*1024**3 and mem['available_commit_bytes']>=3*1024**3,'Insufficient host memory margin')
 return dict(status='PASS',memory=mem,free_cuda_bytes=free,total_cuda_bytes=total,
   memory_advisory=mem['available_ram_bytes']<3*1024**3 or mem['available_commit_bytes']<5*1024**3)
def initialized_model(cfg):
 torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 model=QualityUnetPlusPlus('A2');init=cfg.branch.initialization
 require(sha(init.path)==init.sha256,'Offline snapshot changed')
 model.model.encoder.load_state_dict(torch.load(init.path,map_location='cpu',weights_only=True),strict=True)
 h=hashlib.sha256()
 for k,v in model.model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
 require(h.hexdigest()==cfg.branch.baseline_initialization_sha256 and rng==cfg.branch.baseline_rng_sha256,'Archived control initialization/RNG mismatch')
 return model,h.hexdigest(),rng
class FullTrainer(BranchTrainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution','Full-series notice missing')
  require(verify_notice(cfg.branch.notice['path'])==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract;self.objective=FullObjective(cfg.branch.arm,cfg.branch.coefficient).to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  Trainer.__init__(self,model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()
 def _train_epoch(self,epoch):
  stats=super()._train_epoch(epoch)
  expected=self.CFG.branch.baseline_traces[epoch-1]
  require(expected['epoch']==epoch,'Wrong control trace epoch')
  for key in ('draws','draw_order_sha256','geometry_sha256'):
   require(stats[key]==expected[key],'Archived baseline data/geometry mismatch at epoch'+str(epoch)+':'+key)
  return stats
def execute(path,notice):
 cfg=load_prepared(path);checks=preflight(cfg);binding=verify_notice(notice);cfg=Munch.fromDict(cfg)
 random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 started=time.monotonic();model,initial,rng=initialized_model(cfg);contract,fit,val=loaders(cfg,CACHE)
 cfg.branch.execution_gate='notified_execution';cfg.branch.notice=binding
 trainer=FullTrainer(model,cfg,contract,fit,val,'cuda');result=trainer.train()
 pointer=read(Path(trainer.checkpoint_dir)/'resume.json');totals=result['optimizer_totals']
 require(pointer['last']['epoch']==70 and totals['attempts']==8400 and totals['successful_updates']+totals['amp_skipped']==8400,'Full budget incomplete')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,full70epoch=True,official_test_run=False,
   elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,
   preflight=checks,checkpoint_pointer=pointer,best_sha256=pointer['best']['sha256'],final_sha256=pointer['last']['sha256'],
   paired_archived_control=cfg.branch.baseline_run)
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del model,trainer,fit,val;gc.collect();torch.cuda.empty_cache()
 return result
def prepare():
 require(not(HERE/'prepared').exists(),'Prepared full matrix exists')
 previous=read(ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json')
 cfg0=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
 baseline=[r for r in previous['records'] if r['arm']=='A2'];require({r['seed'] for r in baseline}==set(SEEDS),'Three controls missing')
 binding=[]
 for r in baseline:
  run=Path(r['run']);summary=read(run/'training_summary.json')
  require(summary['last_epoch']==70 and len(r['traces'])==70,'Archived control incomplete')
  require(sha(r['best_checkpoint'])==r['best_sha256'],'Archived best changed')
  require(sha(run/'FIVES/CE_DiceLoss/checkpoint-epoch70.pth')==r['final_sha256'],'Archived final changed')
  binding.append(dict(seed=r['seed'],run=str(run),best_sha256=r['best_sha256'],final_sha256=r['final_sha256'],
   initialization=summary['base_initialization_sha256'],rng=summary['post_initialization_rng_sha256'],
   traces=r['traces'],config_sha256=r['config_sha256']))
 sources={str(p):sha(p) for p in HERE.glob('*.py')}
 old=read(ROOT/'operations/architecture_evaluation_v1/MANIFEST.json')['source_files']
 sources.update({p:s for p,s in old.items() if not p.lower().endswith('.pth')})
 for p in (ROOT/'research/branch_interval_v1').glob('*.py'):sources[str(p)]=sha(p)
 for p in [CACHE/'paths.npz',CACHE/'MANIFEST.json',HERE/'PLAN.json']:sources[str(p)]=sha(p)
 verify_files(sources);directory=HERE/'prepared';directory.mkdir()
 with (directory/'BASELINE_BINDING.json').open('x',encoding='utf-8') as f:json.dump(binding,f,indent=2)
 sources[str(directory/'BASELINE_BINDING.json')]=sha(directory/'BASELINE_BINDING.json')
 records=[]
 for seed in SEEDS:
  anchor=next(x for x in binding if x['seed']==seed)
  for arm in ARMS:
   cfg=copy.deepcopy(cfg0);init=cfg.pop('quality')['initialization']
   cfg.update(seed=seed,seeds=list(SEEDS),epochs=70,save_period=10,
     loss={'type':'BranchObjective','args':{}},save_dir=str(ROOT/'runs/branch_interval_full_v2'/arm/f'seed{seed}'))
   cfg['branch']=dict(arm=arm,coefficient=1. if arm in ('clce','scnp_joint') else .005,
     initialization=init,execution_gate='preparation_only',kind='full70',window=8,rho=.25,
     sources=sources,baseline_run=anchor['run'],baseline_initialization_sha256=anchor['initialization'],
     baseline_rng_sha256=anchor['rng'],baseline_traces=anchor['traces'],cache_directory=str(CACHE),
     user_notice_required=True)
   require(not Path(cfg['save_dir']).exists(),'Full destination exists')
   p=directory/f'{arm}_seed{seed}.json'
   with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
   records.append(dict(arm=arm,seed=seed,config=str(p),sha256=sha(p),run=cfg['save_dir']))
 with (directory/'MATRIX.json').open('x',encoding='utf-8') as f:json.dump(dict(records=records,sources=sources,old_controls_reused=3,new_runs=12,epochs=70,training_started=False),f,indent=2)
 return dict(status='PREPARED',new_full_runs=12,reused_controls=3,epochs=70,planned_attempts=100800,training_started=False)

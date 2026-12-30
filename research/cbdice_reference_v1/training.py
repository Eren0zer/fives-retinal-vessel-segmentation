"""Published cbDice matched reference; long execution requires a scoped notice."""
from pathlib import Path
import sys,json,copy,random,gc,time,shutil
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import canonical_config,object_hash,atomic_json
from research.branch_interval_full_v2.training import FullTrainer,initialized_model,verify_files
from research.cbdice_reference_v1.objective import CbDiceObjective
from research.cbdice_reference_v1.data import loaders
from research.cbdice_reference_v1.official import sha
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
DEST=ROOT/'artifacts/cbdice_reference_preparation_v1_2026-11-30'
OPS=ROOT/'operations/cbdice_reference_v1_2026-11-30'
SEEDS=(23,42,7)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def require(c,t):
 if not c:raise ValueError(t)
def verify_notice(path):
 p=Path(path).resolve();require(p.is_relative_to(OPS) and p.is_file(),'Long-run notice missing')
 note=read(p)
 require(note.get('user_notified') is True and note.get('message_text') and note.get('created_utc') and note.get('scope')=='cbdice-paper-reference-three-seeds70epochs','Incorrect cbDice notice scope')
 return dict(path=str(p),sha256=sha(p))

class ReferenceTrainer(FullTrainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution','cbDice long-run notice required')
  require(verify_notice(cfg.branch.notice['path'])==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract;self.objective=CbDiceObjective(cfg.branch.coefficient).to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  Trainer.__init__(self,model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()

def load_prepared(path):
 p=Path(path).resolve();matrix=read(HERE/'prepared/MATRIX.json')
 matched=[r for r in matrix['records'] if r['config']==str(p)]
 require(len(matched)==1 and sha(p)==matched[0]['sha256'],'Unprepared or changed config')
 verify_files(matrix['sources']);cfg=read(p);require(cfg['branch']['execution_gate']=='preparation_only','Prepared execution gate changed')
 return cfg

def preflight(cfg):
 require(cfg['seed'] in SEEDS and cfg['epochs']==70 and cfg['branch']['arm']=='cbdice_paper_reference','Wrong full comparison scope')
 require(cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2 and cfg['random_seed']==55,'Input protocol changed')
 require(cfg['amp'] is True and not cfg['tta'] and not cfg['clahe'],'Precision/input/inference protocol changed')
 require(cfg['optimizer']==dict(type='Adam',args=dict(lr=.0001,weight_decay=.00001)) and cfg['lr_scheduler']==dict(type='CosineAnnealingLR',args=dict(T_max=70)),'Optimizer/budget changed')
 require(cfg['branch']['coefficient']==.25 and cfg['branch']['alpha']==cfg['branch']['beta']==1 and cfg['branch']['topology_preserving'] is True,'Published loss settings changed')
 require(not Path(cfg['save_dir']).exists(),'Fresh run required; no automatic resume')
 ready=read(HERE/'READINESS.json');require(ready['status']=='PASS','Readiness required')
 verify_files(ready['evidence_files']);verify_files(cfg['branch']['sources'])
 require(shutil.disk_usage(ROOT).free>=24*1024**3,'Disk margin below24GiB')
 require(torch.cuda.is_available(),'CUDA unavailable')
 free,total=torch.cuda.mem_get_info();memory=windows_memory_sample()
 require(free>=3*1024**3 and memory['available_ram_bytes']>=2*1024**3 and memory['available_commit_bytes']>=3*1024**3,'Insufficient RAM/commit/GPU margin')
 return dict(status='PASS',memory=memory,free_cuda_bytes=free,total_cuda_bytes=total)

def execute(path,notice):
 cfg=load_prepared(path);checks=preflight(cfg);binding=verify_notice(notice);cfg=Munch.fromDict(cfg)
 random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 started=time.monotonic();model,initial,rng=initialized_model(cfg);contract,fit,val=loaders(cfg)
 cfg.branch.execution_gate='notified_execution';cfg.branch.notice=binding
 trainer=ReferenceTrainer(model,cfg,contract,fit,val,'cuda');result=trainer.train()
 cp=Path(trainer.checkpoint_dir);pointer=read(cp/'resume.json');totals=result['optimizer_totals']
 require(pointer['last']['epoch']==70 and totals['attempts']==8400 and totals['successful_updates']+totals['amp_skipped']==8400,'Full training budget incomplete')
 for key,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
  require(sha(cp/pointer[key]['file'])==pointer[key]['sha256']==sha(cp/alias),'Checkpoint or alias changed')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,full70epoch=True,official_test_run=False,HRF_run=False,TTA_run=False,
  elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,
  preflight=checks,checkpoint_pointer=pointer,best_sha256=pointer['best']['sha256'],final_sha256=pointer['last']['sha256'],
  scope='Published cbDice reciprocal/TP reference in matched FIVES protocol; not novel method or full original nnU-Net replication')
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del model,trainer,fit,val;gc.collect();torch.cuda.empty_cache()
 return result

def prepare():
 require(not(HERE/'prepared').exists(),'Prepared reference matrix already exists')
 names=('MATH_CHECKS.json','LOADER_RESOURCE_TIMING_CHECKS.json','ADAPTER_CHECKS.json','PROTECTED_AND_INITIALIZATION_CHECKS.json')
 evidence={}
 for name in names:
  p=DEST/name;require(read(p)['status']=='PASS','Readiness check not passed:'+name);evidence[str(p)]=sha(p)
 sources=dict(read(ROOT/'research/branch_interval_full_v2/prepared/MATRIX.json')['sources'])
 sources.update({str(p):sha(p) for p in HERE.glob('*.py')})
 for p in [HERE/'PLAN.json',HERE/'UPSTREAM_SNAPSHOT.json',*list((HERE/'vendor').rglob('*'))]:
  if p.is_file():sources[str(p)]=sha(p)
 verify_files(sources);directory=HERE/'prepared';directory.mkdir();records=[]
 for seed in SEEDS:
  cfg=copy.deepcopy(read(ROOT/'research/branch_interval_full_v2/prepared'/f'clce_seed{seed}.json'))
  cfg.update(save_dir=str(ROOT/'runs/cbdice_reference_v1/cbdice_paper_reference'/f'seed{seed}'),seeds=list(SEEDS))
  for key in ('window','rho','cache_directory'):cfg['branch'].pop(key,None)
  cfg['branch'].update(arm='cbdice_paper_reference',kind='published_cbDice_full70',coefficient=.25,alpha=1,beta=1,
   topology_preserving=True,cb_smooth=.001,official_commit=read(HERE/'PLAN.json')['official_commit'],
   EDT_backend='SciPy_CPU_per_image_exact',sources=sources,proposal_sha256=sha(HERE/'PLAN.json'),execution_gate='preparation_only')
  require(not Path(cfg['save_dir']).exists(),'Fresh reference destination required')
  p=directory/f'cbdice_paper_reference_seed{seed}.json'
  with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
  records.append(dict(seed=seed,arm='cbdice_paper_reference',run=cfg['save_dir'],config=str(p),sha256=sha(p)))
 matrix=dict(records=records,sources=sources,new_runs=3,epochs=70,planned_attempts=25200,training_started=False,official_test=False)
 with (directory/'MATRIX.json').open('x',encoding='utf-8') as f:json.dump(matrix,f,indent=2)
 evidence[str(directory/'MATRIX.json')]=sha(directory/'MATRIX.json')
 with (HERE/'READINESS.json').open('x',encoding='utf-8') as f:json.dump(dict(status='PASS',training_started=False,long_run_notice_pending=True,evidence_files=evidence),f,indent=2)
 return dict(status='PREPARED',new_runs=3,epochs_each=70,planned_attempts=25200,training_started=False)

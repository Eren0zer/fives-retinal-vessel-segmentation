"""Isolated full-budget adapter. Only seed23 paired stage is runnable after notice."""
from pathlib import Path
import sys,json,copy,random,gc,time,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import object_hash,canonical_config,atomic_json
from research.branch_interval_full_v2.training import FullTrainer,initialized_model,verify_files
from research.interval_collar_v1.objective import CollarObjective,ARMS
from research.interval_collar_v1.data import loaders
from research.interval_collar_v1.cache import CACHE,DEST,read,sha
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/interval_collar_seed23_v1_2026-11-29'
PLAN=ROOT/'artifacts/method_decision_v1_2026-11-29/EXPERIMENT_PLAN.json'

def require(condition,message):
 if not condition:raise ValueError(message)
def verify_notice(path):
 p=Path(path).resolve()
 require(p.is_relative_to(OPS) and p.is_file(),'Long-run notice missing')
 n=read(p)
 require(n.get('user_notified') is True and n.get('message_text') and
  n.get('scope')=='two-interval-collar-arms-seed23-70epochs' and n.get('created_utc'),'Wrong long-run notice scope')
 return dict(path=str(p),sha256=sha(p))

class CollarTrainer(FullTrainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution','New training notice required')
  require(verify_notice(cfg.branch.notice['path'])==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract
  self.objective=CollarObjective(cfg.branch.arm,cfg.branch.coefficient,cfg.branch.window,cfg.branch.rho).to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  Trainer.__init__(self,model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()

def load_prepared(path):
 p=Path(path).resolve();matrix=read(HERE/'prepared/MATRIX.json')
 matching=[r for r in matrix['records'] if r['config']==str(p)]
 require(len(matching)==1 and sha(p)==matching[0]['sha256'],'Unprepared or changed config')
 verify_files(matrix['sources']);cfg=read(p)
 require(cfg['branch']['execution_gate']=='preparation_only','Prepared gate changed')
 return cfg

def preflight(cfg):
 require(cfg['seed']==23 and cfg['epochs']==70 and cfg['branch']['arm'] in ARMS,'Only first-stage seed23 is executable')
 require(cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2 and cfg['random_seed']==55,'Data protocol changed')
 require(cfg['optimizer']==dict(type='Adam',args=dict(lr=.0001,weight_decay=.00001)) and
  cfg['lr_scheduler']==dict(type='CosineAnnealingLR',args=dict(T_max=70)),'Optimizer/scheduler changed')
 require(cfg['branch']['window']==8 and cfg['branch']['rho']==.25 and cfg['branch']['radius']==2,'Loss geometry changed')
 require(not cfg['clahe'] and not cfg['tta'] and cfg['amp'] is True,'Input/inference/AMP protocol changed')
 require(not Path(cfg['save_dir']).exists(),'Fresh run required; automatic resume forbidden')
 ready=read(HERE/'READINESS.json');require(ready['status']=='PASS','Readiness missing')
 verify_files(ready['evidence_files']);verify_files(cfg['branch']['sources'])
 require(shutil.disk_usage(ROOT).free>=24*1024**3,'Less than24GiB disk margin')
 require(torch.cuda.is_available(),'CUDA unavailable')
 free,total=torch.cuda.mem_get_info();mem=windows_memory_sample()
 require(free>=3*1024**3 and mem['available_ram_bytes']>=2*1024**3 and mem['available_commit_bytes']>=3*1024**3,'Insufficient GPU/RAM/commit margin')
 return dict(status='PASS',free_cuda_bytes=free,total_cuda_bytes=total,memory=mem)

def execute(path,notice):
 cfg=load_prepared(path);checks=preflight(cfg);binding=verify_notice(notice);cfg=Munch.fromDict(cfg)
 random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 started=time.monotonic();model,initial,rng=initialized_model(cfg);contract,fit,val=loaders(cfg)
 cfg.branch.execution_gate='notified_execution';cfg.branch.notice=binding
 trainer=CollarTrainer(model,cfg,contract,fit,val,'cuda');result=trainer.train()
 pointer=read(Path(trainer.checkpoint_dir)/'resume.json');totals=result['optimizer_totals']
 require(pointer['last']['epoch']==70 and totals['attempts']==8400 and
  totals['successful_updates']+totals['amp_skipped']==8400,'Incomplete full budget')
 for key,alias in [('last','checkpoint-epoch70.pth'),('best','checkpoint-best.pth')]:
  require(sha(Path(trainer.checkpoint_dir)/pointer[key]['file'])==pointer[key]['sha256'],'Committed checkpoint hash mismatch')
  require(sha(Path(trainer.checkpoint_dir)/alias)==pointer[key]['sha256'],'Checkpoint alias mismatch')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,full70epoch=True,official_test_run=False,HRF_run=False,TTA_run=False,
  elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,
  preflight=checks,checkpoint_pointer=pointer,best_sha256=pointer['best']['sha256'],final_sha256=pointer['last']['sha256'],
  paired_archived_control=cfg.branch.baseline_run,scope='Exploratory first-seed attribute-control stage; no automatic remaining seeds')
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del model,trainer,fit,val;gc.collect();torch.cuda.empty_cache()
 return result

def prepare():
 require(not(HERE/'prepared').exists(),'Prepared stage already exists')
 evidence={}
 for name in ('MATH_CHECKS.json','GEOMETRY_CHECKS.json','OWNERSHIP_CHECKS.json','LOADER_CHECKS.json','RESOURCE_CHECKS.json','ADAPTER_CHECKS_v2.json','PROTECTED_CHECKS.json'):
  p=DEST/name;require(read(p)['status']=='PASS','Check missing or failed:'+name);evidence[str(p)]=sha(p)
 effective=read(DEST/'EFFECTIVE_PROTOCOL.json')
 sources=dict(read(ROOT/'research/branch_interval_full_v2/prepared/MATRIX.json')['sources'])
 sources.update({str(p):sha(p) for p in HERE.glob('*.py')})
 for p in [PLAN,CACHE/'MANIFEST.json',DEST/'EFFECTIVE_PROTOCOL.json']:
  sources[str(p)]=sha(p)
 # Per-file cache hashes remain mandatory at first use in every worker, not reread600 times at every epoch.
 verify_files(sources);directory=HERE/'prepared';directory.mkdir();records=[]
 anchor=copy.deepcopy(read(ROOT/'research/branch_interval_full_v2/prepared/clce_seed23.json'))
 for arm in ARMS:
  cfg=copy.deepcopy(anchor);cfg.update(seeds=[23],save_dir=str(ROOT/'runs/interval_collar_v1'/arm/'seed23'))
  cfg['branch'].update(arm=arm,coefficient=effective['coefficient'],window=8,rho=.25,radius=2,
   kind='full70_interval_collar_seed23_stage',sources=sources,cache_directory=str(CACHE),
   execution_gate='preparation_only',proposal_sha256=sha(PLAN),effective_protocol_sha256=sha(DEST/'EFFECTIVE_PROTOCOL.json'))
  require(not Path(cfg['save_dir']).exists(),'New run destination exists')
  p=directory/(arm+'_seed23.json')
  with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
  records.append(dict(arm=arm,seed=23,run=cfg['save_dir'],config=str(p),sha256=sha(p)))
 matrix=dict(records=records,sources=sources,new_runs=2,epochs=70,attempts=16800,conditional_remaining_seeds_not_prepared=[42,7],
  official_test=False,HRF=False,training_started=False)
 with (directory/'MATRIX.json').open('x',encoding='utf-8') as f:json.dump(matrix,f,indent=2)
 evidence[str(directory/'MATRIX.json')]=sha(directory/'MATRIX.json')
 with (HERE/'READINESS.json').open('x',encoding='utf-8') as f:json.dump(dict(status='PASS',evidence_files=evidence,training_started=False,notice_pending=True),f,indent=2)
 return dict(status='PREPARED',new_runs=2,epochs=70,attempts=16800,coefficient=effective['coefficient'],long_training_started=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','execute']);parser.add_argument('--config');parser.add_argument('--notice');args=parser.parse_args()
 print(json.dumps(prepare() if args.action=='prepare' else execute(args.config,args.notice)))

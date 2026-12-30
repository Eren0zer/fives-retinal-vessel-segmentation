"""Full70-epoch paired-rank run, inheriting audited transactional training loop."""
from pathlib import Path
import sys,json,copy,random,gc,time,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import object_hash,canonical_config,atomic_json
from research.branch_interval_full_v2.training import FullTrainer,initialized_model,verify_files
from research.branch_pair_rank_v1.objective import PairObjective
from research.branch_pair_rank_v1.data import loaders
from research.branch_pair_rank_v1.cache import DEST as CACHE,sha,read
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/branch_pair_rank_v1_2026-11-29'
PREP=ROOT/'artifacts/branch_pair_rank_preparation_v1_2026-11-29'
SEEDS=(23,42,7)

def require(c,t):
 if not c:raise ValueError(t)

def verify_notice(path):
 p=Path(path).resolve();require(p.is_relative_to(OPS) and p.is_file(),'Missing pair-rank notice')
 n=read(p)
 require(n.get('user_notified') is True and n.get('user_continuous_run_authorized') is True and n.get('scope')=='one-pair-rank-arm-three-seeds70epochs','Wrong notice scope')
 return dict(path=str(p),sha256=sha(p))

class PairTrainer(FullTrainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution','New training notice required')
  require(verify_notice(cfg.branch.notice['path'])==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract;self.objective=PairObjective(cfg.branch.coefficient,cfg.branch.rho,cfg.branch.margin).to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  Trainer.__init__(self,model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()
 # _train_epoch verifies all archived draw/geometry traces before commit.
 # Validation and70-epoch commit loop are inherited byte-for-byte.

def load_prepared(path):
 p=Path(path).resolve();m=read(HERE/'prepared/MATRIX.json')
 matched=[r for r in m['records'] if r['config']==str(p)]
 require(len(matched)==1 and sha(p)==matched[0]['sha256'],'Unprepared/modified configuration')
 verify_files(m['sources']);cfg=read(p)
 require(cfg['branch']['execution_gate']=='preparation_only','Prepared gate differs')
 return cfg

def preflight(cfg):
 require(cfg['seed'] in SEEDS and cfg['epochs']==70 and cfg['branch']['arm']=='pair_rank','Wrong run matrix')
 require(cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2 and cfg['lr_scheduler']['args']['T_max']==70,'Budget differs')
 require(cfg['branch']['margin']==1. and cfg['branch']['rho']==.25,'Risk definition differs')
 require(not Path(cfg['save_dir']).exists(),'Fresh run required; no automatic resume')
 ready=read(HERE/'READINESS.json');require(ready['status']=='PASS','Readiness required')
 verify_files(ready['evidence_files']);verify_files(cfg['branch']['sources'])
 require(shutil.disk_usage(ROOT).free>=12*1024**3,'Less than12GiB disk margin')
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
 trainer=PairTrainer(model,cfg,contract,fit,val,'cuda');result=trainer.train()
 pointer=read(Path(trainer.checkpoint_dir)/'resume.json');totals=result['optimizer_totals']
 require(pointer['last']['epoch']==70 and totals['attempts']==8400 and totals['successful_updates']+totals['amp_skipped']==8400,'Incomplete full budget')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,full70epoch=True,official_test_run=False,HRF_run=False,
  elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,preflight=checks,
  checkpoint_pointer=pointer,best_sha256=pointer['best']['sha256'],final_sha256=pointer['last']['sha256'],
  paired_archived_control=cfg.branch.baseline_run,method='nearest-GT-background output-logit ranking;branch-balanced hard pairs',
  scope='New candidate trial; generic pairing/ranking matched controls not fully trained; no established novelty or performance claim')
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del model,trainer,fit,val;gc.collect();torch.cuda.empty_cache()
 return result

def prepare():
 require(not (HERE/'prepared').exists(),'Prepared matrix exists')
 effective=read(HERE/'PLAN_EFFECTIVE.json')
 for p in [HERE/'CPU_CHECKS.json',PREP/'LOADER_CHECKS.json',PREP/'RESOURCE_CHECKS.json',PREP/'ADAPTER_CHECKS.json']:require(read(p)['status']=='PASS','Check not passed: '+str(p))
 sources=dict(read(ROOT/'research/branch_interval_full_v2/prepared/MATRIX.json')['sources'])
 sources.update({str(p):sha(p) for p in HERE.glob('*.py')})
 for p in [HERE/'PLAN.json',HERE/'PLAN_EFFECTIVE.json',HERE/'CPU_CHECKS.json',CACHE/'pairs.npz',CACHE/'MANIFEST.json',PREP/'LOADER_CHECKS.json',PREP/'RESOURCE_CHECKS.json',PREP/'ADAPTER_CHECKS.json']:
  sources[str(p)]=sha(p)
 verify_files(sources);(HERE/'prepared').mkdir();records=[]
 for seed in SEEDS:
  cfg=copy.deepcopy(read(ROOT/'research/branch_interval_full_v2/prepared'/f'clce_seed{seed}.json'))
  cfg['save_dir']=str(ROOT/'runs/branch_pair_rank_v1/pair_rank'/f'seed{seed}')
  require(not Path(cfg['save_dir']).exists(),'Planned run already exists')
  cfg['branch'].update(arm='pair_rank',coefficient=effective['coefficient'],rho=.25,margin=1.,
    kind='full70_pair_rank',sources=sources,cache_directory=str(CACHE),pairing='nearest_GT0_Euclidean_canonical',
    proposal_sha256=sha(HERE/'PLAN_EFFECTIVE.json'),execution_gate='preparation_only')
  cfg['branch'].pop('window',None)
  p=HERE/'prepared'/f'pair_rank_seed{seed}.json'
  with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
  records.append(dict(arm='pair_rank',seed=seed,run=cfg['save_dir'],config=str(p),sha256=sha(p)))
 matrix=dict(records=records,sources=sources,new_runs=3,reused_controls=15,epochs=70,optimizer_attempts=25200)
 with (HERE/'prepared/MATRIX.json').open('x',encoding='utf-8') as f:json.dump(matrix,f,indent=2)
 evidence={str(p):sha(p) for p in [HERE/'CPU_CHECKS.json',HERE/'PLAN_EFFECTIVE.json',HERE/'prepared/MATRIX.json',PREP/'LOADER_CHECKS.json',PREP/'RESOURCE_CHECKS.json',PREP/'ADAPTER_CHECKS.json']}
 with (HERE/'READINESS.json').open('x',encoding='utf-8') as f:json.dump(dict(status='PASS',evidence_files=evidence,training_started=False),f,indent=2)
 return dict(status='PREPARED',new_runs=3,epochs=70,attempts=25200,coefficient=effective['coefficient'],official_test_run=False)

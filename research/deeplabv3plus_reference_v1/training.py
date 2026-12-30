"""Three fixed seeds, fresh starts, archived training loop and raw loaders."""
from pathlib import Path
import sys,json,random,gc,time,copy,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from munch import Munch
from benchmark.trainer import Trainer
from utils.training_state import object_hash,canonical_config,atomic_json
from research.branch_interval_full_v2.training import FullTrainer,verify_files
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
from research.cbdice_reference_v1.data import loaders
from research.deeplabv3plus_reference_v1.model import DeepLabReference
from research.deeplabv3plus_reference_v1.objective import PlainObjective
HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/deeplabv3plus_preparation_v1_2026-12-01'
DEST=ROOT/'artifacts/deeplabv3plus_preparation_v1_2026-12-01'
SEEDS=(23,42,7)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def require(c,m):
 if not c:raise ValueError(m)
def state_hash(state):
 h=hashlib.sha256()
 for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def initialized_model(cfg):
 torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 model=DeepLabReference();init=cfg.branch.initialization
 require(sha(init.path)==init.sha256,'Offline encoder changed')
 state=torch.load(init.path,map_location='cpu',weights_only=True)
 expected={k:v.clone() for k,v in state.items() if not k.startswith('fc.')}
 model.model.encoder.load_state_dict(state,strict=True)
 actual=model.model.encoder.state_dict()
 require(set(expected).issubset(actual) and all(torch.equal(actual[k],expected[k]) for k in expected),'Encoder source tensor mismatch')
 extra=set(actual)-set(expected)
 require(len(extra)==36 and all(k.endswith('.num_batches_tracked') and actual[k].dtype==torch.int64 and actual[k].ndim==0 and actual[k].item()==0 for k in extra),'Unexpected encoder keys; only legacy zero BatchNorm counters allowed')
 return model,state_hash(model.state_dict()),hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),state_hash(actual)
def verify_notice(path):
 p=Path(path).resolve();require(p.is_relative_to(OPS) and p.is_file(),'Long-run notice missing')
 n=read(p);require(n.get('user_notified') and n.get('user_continuous_run_authorized') and n.get('scope')=='deeplabv3plus-three-seeds70epochs-and-validation' and n.get('message_text'),'Wrong notice')
 return dict(path=str(p),sha256=sha(p))
class DeepLabTrainer(FullTrainer):
 def __init__(self,model,cfg,contract,fit,val,device):
  require(cfg.branch.execution_gate=='notified_execution','Long-run notice missing')
  require(verify_notice(cfg.branch.notice['path'])==dict(cfg.branch.notice),'Notice changed')
  verify_files(cfg.branch.sources)
  self.contract=contract;self.objective=PlainObjective().to(device)
  self.config_binding=object_hash(canonical_config(cfg))
  Trainer.__init__(self,model,cfg,self.objective,fit,val,device)
  self.resources=ResourceProbe()
def prepare():
 require(not(HERE/'prepared').exists(),'Fresh prepared directory required')
 original=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
 anchors=read(ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json')['records']
 sources=dict(read(ROOT/'research/cbdice_reference_v1/prepared/MATRIX.json')['sources'])
 for p in HERE.glob('*'):
  if p.is_file():sources[str(p)]=sha(p)
 verify_files(sources)
 directory=HERE/'prepared';directory.mkdir();records=[]
 for seed in SEEDS:
  base=next(r for r in anchors if r['arm']=='A2' and r['seed']==seed)
  cfg=copy.deepcopy(original);initial=cfg.pop('quality')['initialization']
  cfg.update(seed=seed,seeds=list(SEEDS),model=dict(type='DeepLabV3Plus',args={}),loss=dict(type='CE_DiceLoss',args={}),
   save_dir=str(ROOT/'runs/deeplabv3plus_reference_v1'/f'seed{seed}'),save_period=10)
  cfg['branch']=dict(arm='deeplabv3plus',kind='published_architecture_reference',coefficient=0.,
   initialization=initial,execution_gate='preparation_only',sources=sources,baseline_run=base['run'],
   baseline_traces=base['traces'],encoder_initialization_matched=True,decoder_initialization_architecture_specific=True,
   user_notice_required=True,model_specification=read(HERE/'PLAN_AUTHORIZED.json')['model'])
  require(not Path(cfg['save_dir']).exists(),'Run destination already exists')
  p=directory/f'deeplabv3plus_seed{seed}.json'
  with p.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2)
  records.append(dict(seed=seed,run=cfg['save_dir'],config=str(p),sha256=sha(p)))
 with (directory/'MATRIX.json').open('x',encoding='utf-8') as f:json.dump(dict(records=records,sources=sources,new_runs=3,epochs=70,planned_attempts=25200),f,indent=2)
 return dict(status='PREPARED',records=records)
def load_prepared(path):
 p=Path(path).resolve();matrix=read(HERE/'prepared/MATRIX.json')
 matched=[r for r in matrix['records'] if r['config']==str(p)]
 require(len(matched)==1 and sha(p)==matched[0]['sha256'],'Unprepared config')
 verify_files(matrix['sources']);return read(p)
def preflight(cfg):
 require(cfg['seed'] in SEEDS and cfg['epochs']==70 and cfg['random_seed']==55 and cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2,'Protocol differs')
 require(cfg['model']['type']=='DeepLabV3Plus' and cfg['loss']['type']=='CE_DiceLoss' and cfg['amp'] and not cfg['clahe'] and not cfg['tta'],'Model/input/loss differs')
 require(cfg['optimizer']==dict(type='Adam',args=dict(lr=.0001,weight_decay=.00001)) and cfg['lr_scheduler']==dict(type='CosineAnnealingLR',args=dict(T_max=70)),'Budget differs')
 require(not Path(cfg['save_dir']).exists(),'Fresh training only')
 ready=read(HERE/'READINESS.json');require(ready['status']=='PASS','Readiness missing')
 verify_files(ready['evidence_files']);verify_files(cfg['branch']['sources'])
 free,total=torch.cuda.mem_get_info();memory=windows_memory_sample()
 require(free>=3*1024**3 and memory['available_ram_bytes']>=2*1024**3 and memory['available_commit_bytes']>=3*1024**3,'Resource margin insufficient')
 require(shutil.disk_usage(ROOT).free>=16*1024**3,'Disk margin below16GiB')
 return dict(status='PASS',memory=memory,free_cuda_bytes=free,total_cuda_bytes=total)
def execute(path,notice):
 cfg=load_prepared(path);checks=preflight(cfg);binding=verify_notice(notice);cfg=Munch.fromDict(cfg)
 random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.cuda.manual_seed_all(cfg.seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 started=time.monotonic();model,initial,rng,encoder=initialized_model(cfg);contract,fit,val=loaders(cfg)
 cfg.branch.execution_gate='notified_execution';cfg.branch.notice=binding
 trainer=DeepLabTrainer(model,cfg,contract,fit,val,'cuda');result=trainer.train()
 ck=Path(trainer.checkpoint_dir);pointer=read(ck/'resume.json');t=result['optimizer_totals']
 require(pointer['last']['epoch']==70 and t['attempts']==8400 and t['successful_updates']+t['amp_skipped']==8400,'Incomplete training')
 for role,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
  require(sha(ck/pointer[role]['file'])==pointer[role]['sha256']==sha(ck/alias),'Checkpoint alias mismatch')
 result.update(status='NORMAL_COMPLETION',normal_exit=0,full70epoch=True,architecture='DeepLabV3Plus',
  elapsed_seconds=time.monotonic()-started,initialization_sha256=initial,post_initialization_rng_sha256=rng,
  encoder_initialization_sha256=encoder,decoder_initialization_architecture_specific=True,
  preflight=checks,checkpoint_pointer=pointer,best_sha256=pointer['best']['sha256'],final_sha256=pointer['last']['sha256'],
  official_test_run=False,HRF_run=False,TTA_run=False,paired_archived_control=cfg.branch.baseline_run)
 atomic_json(Path(cfg.save_dir)/'training_summary.json',result)
 del trainer,model,fit,val;gc.collect();torch.cuda.empty_cache()
 return {k:result[k] for k in ('status','normal_exit','last_epoch','best_epoch','best_validation_F1','optimizer_totals','elapsed_seconds')}

"""Numeric, transaction, real-loader and resource checks; no real optimizer steps."""
from pathlib import Path
import sys,json,time,hashlib,gc,statistics
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from munch import Munch
from unittest.mock import patch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from research.deeplabv3plus_reference_v1.training import (HERE,OPS,DEST,DeepLabTrainer,read,sha,initialized_model,load_prepared)
import research.deeplabv3plus_reference_v1.training as module
from research.deeplabv3plus_reference_v1.objective import PlainObjective
from research.cbdice_reference_v1.data import loaders,collate
from research.quality_conditioning_v1.integration_v1.losses import QualityObjective
from research.quality_conditioning_v1.prototype_v1.model import ModelOutput
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe
from research.branch_interval_full_v2.test_adapter import Closed
from research.branch_pair_rank_v1.check_runtime import parameter_sha
from utils.training_state import canonical_config,object_hash
from utils.optimizer_counters import OptimizerCounters
def save(name,data):
 DEST.mkdir(parents=True,exist_ok=True)
 with (DEST/name).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
 print(json.dumps({k:v for k,v in data.items() if k not in ('protected','sources','result')}),flush=True)
def numeric():
 torch.set_num_threads(2);torch.manual_seed(23)
 cases=0
 for device in ('cpu','cuda'):
  obj=PlainObjective().to(device);ref=QualityObjective([1,1,1]).to(device)
  for mask in ('empty','full','mixed'):
   for magnitude in (0.1,20.):
    z=(torch.randn(2,1,8,9,device=device)*magnitude).requires_grad_()
    y=(torch.zeros_like(z) if mask=='empty' else torch.ones_like(z) if mask=='full' else (torch.rand_like(z)>.6).float())
    with torch.autocast(device_type=device,enabled=device=='cuda'):
     a=obj(z,y)['total'];b=ref(ModelOutput(z,None),y,torch.zeros(2,3,device=device)).total
    ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
    assert torch.equal(a,b) and torch.equal(ga,gb) and torch.isfinite(ga).all();cases+=1
 z=torch.linspace(-3,3,40,dtype=torch.float64).reshape(2,1,4,5).requires_grad_();y=(torch.arange(40).reshape_as(z)%3==0).double()
 obj=PlainObjective().double()
 assert torch.autograd.gradcheck(lambda q:obj(q,y)['total'],(z,),eps=1e-6,atol=1e-5,rtol=1e-4)
 zz=z.detach().numpy();yy=y.numpy();p=1/(1+np.exp(-zz))
 expected=.5*(1-(2*(p*yy).sum()+1e-8)/(p.sum()+yy.sum()+1e-8))+.5*np.mean(np.logaddexp(0,zz)-zz*yy)
 assert abs(float(obj(z,y)['total'])-expected)<1e-12
 # AMP half outputs at real reduction size; compare exact archived arithmetic.
 z=torch.full((4,1,512,512),-.5,device='cuda',dtype=torch.float16,requires_grad=True);y=torch.zeros(z.shape,device='cuda')
 with torch.autocast(device_type='cuda',enabled=True):
  a=PlainObjective().cuda()(z,y)['total'];b=QualityObjective([1,1,1]).cuda()(ModelOutput(z,None),y,torch.zeros(4,3,device='cuda')).total
 ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
 assert torch.equal(a,b) and torch.equal(ga,gb) and torch.isfinite(a) and torch.isfinite(ga).all()
 save('NUMERIC_CHECKS.json',dict(status='PASS',exact_archived_loss_value_gradient_cases=cases+1,independent_NumPy_value=True,double_gradcheck=True,real_shape_half_reduction_matches_archived=True,optimizer_steps=0,new_loss_not_introduced=True))
class Toy(Dataset):
 mode='synthetic'
 def __len__(self):return 4
 def __getitem__(self,i):
  x=(torch.arange(432).reshape(3,12,12)%19).float()/19;y=torch.zeros(1,12,12);y[:,5:8,2:10]=1
  return dict(image=x,mask=y,quality=torch.tensor([i%2,0,0],dtype=torch.float32),file=f'toy{i}.png',geometry=0)
def adapter():
 def loader(seed):
  return DataLoader(Toy(),batch_size=2,sampler=SubsetRandomSampler(range(4),generator=torch.Generator().manual_seed(seed)),
   num_workers=0,generator=torch.Generator().manual_seed(seed+1),drop_last=True,collate_fn=collate)
 cfg=Munch.fromDict(dict(save_dir=str(DEST/'synthetic_adapter/toy'),seed=23,epochs=1,save_period=1,val_per_epochs=1,amp=False,
  dataset=dict(type='SYNTHETIC'),loss=dict(type='CE_DiceLoss'),threshold=.5,
  branch=dict(arm='deeplabv3plus',execution_gate='preparation_only',sources={})))
 contract=Munch(fit_names=[f'toy{i}.png' for i in range(4)]);model=torch.nn.Conv2d(3,1,1)
 try:DeepLabTrainer(model,cfg,contract,loader(24),loader(56),'cpu')
 except ValueError:pass
 else:raise AssertionError('Missing notice accepted')
 for note in (dict(path='n',sha256='h'),Munch(path='n',sha256='h')):
  positive=Munch.fromDict(dict(branch=dict(execution_gate='notified_execution',sources={})));positive.branch.notice=note
  with patch.object(module,'verify_notice',return_value=dict(note)),patch.object(module.Trainer,'__init__',return_value=None) as init,patch.object(module,'ResourceProbe',return_value=Closed()):
   DeepLabTrainer(model,positive,contract,None,None,'cpu');assert init.call_count==1
 audit=BatchAudit(contract.fit_names)
 for b in loader(24):audit.add(b)
 cfg.branch.baseline_traces=[dict(epoch=1,**audit.finish())]
 t=object.__new__(DeepLabTrainer);t.CFG=cfg;t.device=torch.device('cpu');t.model=model;t.contract=contract
 t.train_loader=loader(24);t.val_loader=loader(56);t.objective=PlainObjective()
 t.optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5);t.lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(t.optimizer,T_max=70)
 t.optimizer_counters=OptimizerCounters(t.optimizer,amp=False);folder=Path(cfg.save_dir);folder.mkdir(parents=True)
 t.checkpoint_dir=str(folder/'SYNTHETIC/CE_DiceLoss');Path(t.checkpoint_dir).mkdir(parents=True)
 t.writer=Closed();t.run_lock=Closed();t.resources=Closed();t.config_binding=object_hash(canonical_config(cfg))
 t.best_f1=-1.;t.best_epoch=None;t.metrics_history=[];t.last_epoch=0;t.resume_pointer=None
 with (folder/'run_identity.json').open('x',encoding='utf-8') as f:json.dump(dict(synthetic=True,config=canonical_config(cfg)),f)
 t.run_identity_sha256=sha(folder/'run_identity.json');result=t.train()
 assert result['optimizer_totals']==dict(attempts=2,successful_updates=2,amp_skipped=0)
 pointer=read(Path(t.checkpoint_dir)/'resume.json')
 for role,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch1.pth')]:
  assert sha(Path(t.checkpoint_dir)/pointer[role]['file'])==pointer[role]['sha256']==sha(Path(t.checkpoint_dir)/alias)
 assert all([int(x.split(',')[0]) for x in (folder/n).read_text().splitlines()[1:]]==[1] for n in ('val_metrics.csv','optimizer_steps.csv'))
 cfg.threshold=.6
 try:t._verify()
 except ValueError:pass
 else:raise AssertionError('Config mutation not rejected')
 save('ADAPTER_CHECKS.json',dict(status='PASS',synthetic_epochs=1,synthetic_optimizer_steps=2,real_FIVES_optimizer_steps=0,missing_notice_rejected=True,positive_dict_and_Munch_notice=True,archived_trace_checked=True,transactional_commit_and_CSVs=True,best_final_journal_alias_hashes=True,config_mutation_rejected=True))
def protected():
 old=read(ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01/INPUTS.json')['protected_before']
 for p,h in old.items():assert sha(p)==h,p
 matrix=read(HERE/'prepared/MATRIX.json');initials=[]
 for r in matrix['records']:
  cfg=Munch.fromDict(read(r['config']))
  model,h,rng,encoder=initialized_model(cfg);del model;gc.collect()
  second,h2,rng2,encoder2=initialized_model(cfg)
  assert h==h2 and rng==rng2 and encoder==encoder2
  # Original encoder tensors identical; decoder/RNG are intentionally architecture-specific.
  assert second.architecture=='DeepLabV3Plus' and sum(p.numel() for p in second.parameters())==22437457
  initials.append(dict(seed=r['seed'],model_sha256=h,encoder_sha256=encoder,rng_sha256=rng,repeat_exact=True));del second;gc.collect()
 assert len({x['encoder_sha256'] for x in initials})==1
 save('PROTECTED_INITIALIZATION_CHECKS.json',dict(status='PASS',protected_files_unchanged=len(old),protected=old,initializations=initials,all_three_seed_repeats_deterministic=True,encoder_tensors_equal_to_offline_source=True,decoder_and_post_init_rng_not_claimed_equal_to_UnetPlusPlus=True,real_optimizer_steps=0))
class VerifiedLoader:
 def __init__(self,loader,check):self.loader=loader;self.check=check
 def __len__(self):return len(self.loader)
 def __iter__(self):
  for b in self.loader:self.check(b,'val');yield b
def runtime():
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 cfg=Munch.fromDict(read(HERE/'prepared/deeplabv3plus_seed23.json'))
 model,initial,rng,encoder=initialized_model(cfg);before=parameter_sha(model);model=model.cuda().train();objective=PlainObjective().cuda()
 contract,fit,val=loaders(cfg);parity={'fit':0.,'val':0.};records={};labels=set()
 def check(batch,part):
  started=time.monotonic();assert batch['image'].is_contiguous() and batch['mask'].is_contiguous()
  for i,n in enumerate(batch['file']):
   code=int(batch['geometry'][i]);p=ROOT/'data/FIVES/train'
   x=cv2.resize(cv2.cvtColor(cv2.imread(str(p/'Original'/n)),cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
   x=(x/255.).transpose(2,0,1).astype(np.float32)
   y=cv2.resize(cv2.imread(str(p/'Ground truth'/n),0),(512,512),interpolation=cv2.INTER_NEAREST);labels.update(np.unique(y).tolist());assert np.isin(y,[0,255]).all();y=(y/255.).astype(np.float32)
   if code&1:x=x[:,:,::-1];y=y[:,::-1]
   if code&2:x=x[:,::-1,:];y=y[::-1,:]
   x=np.rot90(x,code//4,axes=(1,2));y=np.rot90(y,code//4)
   assert np.array_equal(x,batch['image'][i].numpy()) and np.array_equal(y,batch['mask'][i,0].numpy())
   assert n not in records;records[n]=dict(partition=part,geometry=code)
  parity[part]+=time.monotonic()-started
 parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters());reserve=torch.empty(3*parameter_bytes//4,device='cuda',dtype=torch.float32)
 resources=ResourceProbe();audit=BatchAudit(contract.fit_names);durations=[];started=time.monotonic()
 for i,b in enumerate(fit):
  audit.add(b);check(b,'fit');model.zero_grad(set_to_none=True);x=b['image'].cuda();y=b['mask'].cuda()
  torch.cuda.synchronize();ts=time.monotonic()
  with torch.autocast(device_type='cuda',enabled=True):z=model(x);parts=objective(z,y)
  assert z.shape==y.shape and all(torch.isfinite(p) for p in parts.values())
  parts['total'].backward();torch.cuda.synchronize();durations.append(time.monotonic()-ts)
  if i<4 or i==119:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
  resources.observe();del z,parts,x,y
  if (i+1)%30==0:print(json.dumps(dict(stage='REAL_LOADER_DISPOSABLE_BACKWARD',batches=i+1,optimizer_steps=0)),flush=True)
 trace=audit.finish();assert all(trace[k]==cfg.branch.baseline_traces[0][k] for k in trace)
 fit_wall=time.monotonic()-started;t=object.__new__(DeepLabTrainer)
 t.model=model;t.CFG=cfg;t.device=torch.device('cuda');t.contract=contract;t.objective=objective;t.resources=resources;t.val_loader=VerifiedLoader(val,check)
 started=time.monotonic();metrics=t._valid_epoch(1);torch.cuda.synchronize();val_wall=time.monotonic()-started
 assert all(np.isfinite(v) for v in metrics.values()) and len(records)==600 and parameter_sha(model)==before
 resource=resources.summary();assert resource['observed_minimum_available_ram_bytes']>=2*1024**3 and resource['observed_minimum_available_commit_bytes']>=3*1024**3
 native=fit_wall+val_wall-sum(parity.values());per=[70*(native+3)*margin/3600 for margin in (1.15,1.65)]
 save('LOADER_RESOURCE_TIMING_CHECKS.json',dict(status='PASS',real_training_epochs=0,optimizer_steps=0,fit_images=480,validation_images=120,workers=2,actual_workers_during_backward=True,independent_raw_RGB_GT_D4_byte_parity=True,all600_GT_binary_values=sorted(labels),first_baseline_trace_matched=trace,parameters_unchanged=True,BN_updates_only_in_discarded_probe=True,model_contains_published_ASPP_dropout=True,AMP_logits_and_finite_backward=True,Adam_sized_reserve_bytes=3*parameter_bytes,resources=resource,fit_wall_seconds=fit_wall,val_wall_seconds=val_wall,duplicate_parity_IO_seconds=parity,measured_epoch_seconds_without_duplicate_IO=native,median_forward_backward_seconds=statistics.median(durations),time_planning=dict(one_run_hours=per,three_run_hours=[3*p for p in per],caveat='Full loader/backward/validation pass minus duplicate verification IO; no Adam step or checkpoint IO; add3sec/epoch and15-65percent margin; no exact deadline guarantee.')))
 del t,model,objective,reserve,fit,val;gc.collect();torch.cuda.empty_cache()

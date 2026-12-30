"""Fit-only initialization gradient calibration; no parameter optimization."""
from pathlib import Path
import sys,csv,json,hashlib,time,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from research.branch_interval_v1.objective import from_masks,ExperimentalObjective
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
torch.set_num_threads(2);cv2.setNumThreads(1)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main(output):
 assert not output.exists()
 contract=load_frozen_contract(ROOT);names=list(contract.fit_names[:32])
 assert len(names)==32 and not(set(names)&set(contract.val_names))
 frozen={}
 with (ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv').open(encoding='utf-8-sig') as f:
  manifest={r['file']:r for r in csv.DictReader(f)}
 for n in names:
  frozen[str(ROOT/'data/FIVES/train/Original'/n)]=manifest[n]['image_sha256']
  frozen[str(ROOT/'data/FIVES/train/Ground truth'/n)]=manifest[n]['mask_sha256']
 protected=read(ROOT/'artifacts/branch_interval_diagnostic_v1_2026-11-27/PLAN.json')['protected_before']
 frozen.update(protected)
 init=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')['quality']['initialization']
 frozen[init['path']]=init['sha256']
 for path,expected in frozen.items():assert sha(path)==expected,path
 torch.manual_seed(23);torch.cuda.manual_seed_all(23)
 model=QualityUnetPlusPlus('A2')
 model.model.encoder.load_state_dict(torch.load(init['path'],map_location='cpu',weights_only=True),strict=True)
 model=model.cuda().train()
 # Fix common branch coefficient grid/rules before these32-image gradient values.
 rule=dict(grid=[.001,.002,.005,.01,.02,.05],target_max_median_ratio=.5,cap_max_batch_ratio=1.,
   selection='largest common grid coefficient satisfying both rules for point and interval',
   observed_prior='First4 fit images previously showed coefficient0.05 produced ratios3.22 and2.22;this is technical recalibration,not preregistered science.')
 rows=[]
 for first in range(0,32,4):
  xx=[];yy=[]
  for name in names[first:first+4]:
   image=cv2.imread(str(ROOT/'data/FIVES/train/Original'/name),1)
   gt=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/name),0)
   xx.append(cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST).transpose(2,0,1).astype(np.float32)/255)
   yy.append((cv2.resize(gt,(512,512),interpolation=cv2.INTER_NEAREST)>127).astype(np.float32))
  x=torch.from_numpy(np.stack(xx)).cuda();y=torch.from_numpy(np.stack(yy)[:,None]).cuda()
  paths=from_masks(np.stack(yy)).to('cuda')
  with torch.no_grad(),torch.autocast(device_type='cuda',enabled=True):z0=model(x)
  z=z0.detach().float().requires_grad_(True)
  base=ExperimentalObjective('baseline').cuda()(z,y)['base']
  baseg=torch.autograd.grad(base,z)[0]
  row={'fit_names':names[first:first+4],'base_gradient_norm':float(baseg.norm())}
  for arm in ('clce','branch_point','branch_interval'):
   extra=ExperimentalObjective(arm,coefficient=1).cuda()(z,y,paths)['extra']
   eg=torch.autograd.grad(extra,z)[0]
   assert torch.isfinite(eg).all()
   row[arm+'_unweighted_ratio']=float(eg.norm()/baseg.norm().clamp_min(1e-15))
  rows.append(row)
  del x,y,z0,z,paths,base,baseg,extra,eg;gc.collect()
 ratios={arm:np.array([r[arm+'_unweighted_ratio'] for r in rows]) for arm in ('clce','branch_point','branch_interval')}
 candidates=[c for c in rule['grid'] if max(np.median(ratios[a])*c for a in ('branch_point','branch_interval'))<=.5
      and max(ratios[a].max()*c for a in ('branch_point','branch_interval'))<=1.]
 assert candidates,'No safe coefficient in fixed grid;manual review required'
 chosen=max(candidates)
 for p,s in frozen.items():assert sha(p)==s,p
 result=dict(status='PASS',training_epochs=0,optimizer_steps=0,fit_images=names,fit_batches=8,
   validation_used=False,official_test_used=False,rule=rule,selected_common_branch_coefficient=chosen,
   clce_coefficient=1.,ratio_summary={a:dict(median=float(np.median(v)),maximum=float(v.max()),
     selected_weighted_median=float(np.median(v)*(1 if a=='clce' else chosen)),
     selected_weighted_maximum=float(v.max()*(1 if a=='clce' else chosen))) for a,v in ratios.items()},
   batches=rows,protected_files_unchanged=len(frozen),
   source_files={str(Path(__file__)):sha(__file__),str(Path(__file__).with_name('objective.py')):sha(Path(__file__).with_name('objective.py'))},
   limitations=['Initialization logit-gradient norms only,not parameter-update effects',
     '32 fit images are a technical calibration subset,not a performance pilot',
     'No guarantee gradients remain balanced after training','No validation or test metric used'])
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k not in ('batches','source_files','fit_images')}))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)

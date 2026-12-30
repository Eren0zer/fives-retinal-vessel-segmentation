"""Fresh baseline inference check using the exact current inference settings."""
from pathlib import Path
import sys,json,csv,hashlib,gc,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.branch_interval_validation_v1.evaluate import sha,read,rows,write,require,score
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
OUT=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'
DEST=OUT/'baseline_recheck'
require(not DEST.exists(),'Fresh audit directory required');DEST.mkdir()
torch.set_num_threads(2);cv2.setNumThreads(1)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
registry=read(OUT/'REGISTRY.json');names=read(OUT/'INPUTS.json')['names'];inputs=[]
for name in names:
 p=ROOT/'data/FIVES/train/Original'/name
 b=cv2.resize(cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
 inputs.append(np.transpose(b.astype(np.float32)/255,(2,0,1)))
receipts=[]
for r in registry:
 if r['arm']!='baseline':continue
 require(sha(r['checkpoint'])==r['checkpoint_sha256'],'Baseline checkpoint changed')
 model=QualityUnetPlusPlus('A2');state=torch.load(r['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 model.load_state_dict(state['state_dict'],strict=True);del state
 model=model.cuda().eval();out=[]
 with torch.inference_mode():
  for start in range(0,120,4):
   x=torch.from_numpy(np.stack(inputs[start:start+4])).cuda()
   with torch.autocast(device_type='cuda',enabled=True):p=model(x).sigmoid()
   out.extend(np.rint(p.float().cpu().numpy()[:,0]*255).astype(np.uint8))
 probs=np.stack(out)
 old=next(x for x in read(OUT/'RESULTS.json')['inference'] if x['arm']=='baseline' and x['seed']==r['seed'])
 with np.load(old['prediction_path'],allow_pickle=False) as z:
  require(z['files'].tolist()==names,'Cache order mismatch');cached=z['probabilities']
  diff=probs.astype(np.int16)-cached.astype(np.int16)
  check=dict(seed=r['seed'],checkpoint_sha256=r['checkpoint_sha256'],different_uint8_pixels=int(np.count_nonzero(diff)),maximum_uint8_difference=int(np.abs(diff).max()),different_binary_pixels=int(np.count_nonzero((probs>=128)!=(cached>=128))))
 path=DEST/f"baseline_seed{r['seed']}.npz"
 with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=probs)
 check.update(prediction_path=str(path),prediction_sha256=sha(path));receipts.append(check)
 del model,x,p,probs;gc.collect();torch.cuda.empty_cache()
result=dict(status='PASS' if all(x['different_binary_pixels']==0 for x in receipts) else 'REANALYSIS_REQUIRED',
 no_training=True,official_test_forward_passes=0,new_validation_forward_passes=360,receipts=receipts,source_sha256=sha(__file__),
 meaning='Fresh current-settings baseline masks must match cached masks exactly before mixing cached controls with current-model binary endpoints.')
write(DEST/'RESULTS.json',result);print(json.dumps(result))

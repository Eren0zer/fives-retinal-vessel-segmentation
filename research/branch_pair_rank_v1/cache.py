"""Deterministic closest true-background coordinate per cached GT path point."""
from pathlib import Path
import json,csv
import numpy as np,cv2
from scipy import ndimage as ndi
from research.branch_interval_v1.cache import ROOT,PathCache,sha,read
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
BASE=ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27/path_cache'
DEST=ROOT/'artifacts/branch_pair_rank_preparation_v1_2026-11-29/pair_cache'

def nearest_background(gt,points):
 gt=np.asarray(gt,dtype=bool);points=np.asarray(points,dtype=np.int64)
 if gt.ndim!=2 or points.ndim!=2 or points.shape[1]!=2:raise ValueError('Invalid mask/point dimensions')
 if gt.all():return None
 _,indices=ndi.distance_transform_edt(gt,return_indices=True)
 background=np.column_stack((indices[0][points[:,0],points[:,1]],indices[1][points[:,0],points[:,1]])).astype(np.int64)
 if not gt[points[:,0],points[:,1]].all() or gt[background[:,0],background[:,1]].any():raise ValueError('Pair label violation')
 return background

def build():
 if DEST.exists():raise ValueError('Fresh cache required')
 contract=load_frozen_contract(ROOT);cache=PathCache(BASE);cache._load();a=cache._loaded
 with (ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv').open(encoding='utf-8-sig') as f:frozen={r['file']:r for r in csv.DictReader(f)}
 backgrounds=[];records=[];protected={}
 for name in a['names'].tolist():
  p=ROOT/'data/FIVES/train/Ground truth'/name
  if sha(p)!=frozen[name]['mask_sha256']:raise ValueError('Frozen GT changed')
  protected[str(p)]=frozen[name]['mask_sha256']
  gt=cv2.resize(cv2.imread(str(p),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  i=cache._index[name];first=int(a['image_offsets'][i]);last=int(a['image_offsets'][i+1]);begin=int(a['path_offsets'][first]);end=int(a['path_offsets'][last])
  coords=a['coords'][begin:end].astype(np.int64)
  bg=nearest_background(gt,coords)
  if bg is None:raise ValueError('Real GT has no background: '+name)
  backgrounds.append(bg.astype(np.uint16))
  records.append(dict(file=name,partition='fit' if name in contract.fit_names else 'val',points=len(coords),
    unique_background_points=len(np.unique(bg,axis=0)),mean_pair_distance=float(np.linalg.norm(coords-bg,axis=1).mean()) if len(coords) else 0.))
 DEST.mkdir()
 target=DEST/'pairs.npz'
 with target.open('xb') as f:np.savez_compressed(f,names=a['names'],coords=a['coords'],background=np.concatenate(backgrounds),path_offsets=a['path_offsets'],image_offsets=a['image_offsets'],cycles=a['cycles'])
 report=dict(status='COMPLETE',fit=480,validation=120,official_test=0,pair_points=len(a['coords']),cache_sha256=sha(target),
   original_cache_sha256=sha(BASE/'paths.npz'),recipe='Closest GT=0 pixel to each canonical junction-excluded GT path point, Euclidean EDT; SciPy deterministic canonical tie handling; transformed with exact same geometry; no new sampling RNG.',
   minimum_background_distance=1,GT_guard='GT point=1 and paired background=0, every coordinate',records=records,protected_GT=protected)
 with (DEST/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 return {k:v for k,v in report.items() if k not in ('records','protected_GT')}

class PairCache:
 def __init__(self,directory=DEST):
  self.directory=Path(directory);self.manifest=read(self.directory/'MANIFEST.json');self._loaded=None
  if self.manifest['status']!='COMPLETE' or sha(self.directory/'pairs.npz')!=self.manifest['cache_sha256']:raise ValueError('Changed pair cache')
 def __getstate__(self):
  d=dict(self.__dict__);d['_loaded']=None;return d
 def _load(self):
  if self._loaded is None:
   with np.load(self.directory/'pairs.npz',allow_pickle=False) as z:self._loaded={k:z[k] for k in z.files}
   self._index={str(n):i for i,n in enumerate(self._loaded['names'])}
 def get(self,name):
  self._load();a=self._loaded;i=self._index[name];out=[]
  for k in range(int(a['image_offsets'][i]),int(a['image_offsets'][i+1])):
   start,end=int(a['path_offsets'][k]),int(a['path_offsets'][k+1])
   out.append((a['coords'][start:end].astype(np.int64),a['background'][start:end].astype(np.int64),bool(a['cycles'][k])))
  return out
if __name__=='__main__':print(json.dumps(build()))

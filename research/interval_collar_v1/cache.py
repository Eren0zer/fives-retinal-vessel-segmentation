"""Canonical GT0 collar ownership. Cache construction changes no image or mask."""
from pathlib import Path
import sys,json,csv,time
from collections import OrderedDict
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,scipy
from scipy import ndimage as ndi
from research.branch_interval_v1.cache import PathCache,read,sha
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
OLD=ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27/path_cache'
DEST=ROOT/'artifacts/interval_collar_preparation_v1_2026-11-29'
CACHE=DEST/'collar_cache'

def ownership(mask,paths):
 mask=np.asarray(mask,dtype=bool)
 points=np.concatenate([p for p,_ in paths]) if paths else np.empty((0,2),dtype=np.int64)
 if len(points)==0:return np.empty((0,2),np.uint16),np.empty(0,np.uint32),np.empty(0,np.uint32)
 assert len(np.unique(points,axis=0))==len(points) and mask[points[:,0],points[:,1]].all()
 core=np.zeros_like(mask);core[points[:,0],points[:,1]]=True
 lookup=np.full(mask.shape,-1,np.int64);lookup[points[:,0],points[:,1]]=np.arange(len(points))
 near=(~mask)&(ndi.distance_transform_edt(~mask)<=2)
 coords=np.argwhere(near)
 nearest=ndi.distance_transform_edt(~core,return_distances=False,return_indices=True)
 owners=lookup[nearest[0,coords[:,0],coords[:,1]],nearest[1,coords[:,0],coords[:,1]]]
 assert (owners>=0).all()
 order=np.argsort(owners,kind='stable');coords=coords[order];owners=owners[order]
 counts=np.bincount(owners,minlength=len(points))
 return coords.astype(np.uint16),owners.astype(np.uint32),counts.astype(np.uint32)

def build():
 if CACHE.exists():raise ValueError('Fresh cache destination required')
 contract=load_frozen_contract(ROOT);old=PathCache(OLD);names=sorted(contract.fit_names+contract.val_names)
 with (ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv').open(encoding='utf-8-sig') as f:manifest={r['file']:r for r in csv.DictReader(f)}
 CACHE.mkdir(parents=True);records=[];started=time.monotonic()
 for name in names:
  p=ROOT/'data/FIVES/train/Ground truth'/name;digest=sha(p)
  assert digest==manifest[name]['mask_sha256']
  mask=cv2.resize(cv2.imread(str(p),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  paths=old.get(name);coords,owners,counts=ownership(mask,paths)
  target=CACHE/(name+'.npz')
  with target.open('xb') as f:np.savez_compressed(f,coords=coords,owners=owners,counts=counts)
  records.append(dict(file=name,partition='fit' if name in contract.fit_names else 'val',GT_sha256=digest,
    core_points=len(counts),background_pixels=len(coords),cache_sha256=sha(target)))
 for r in records:assert sha(ROOT/'data/FIVES/train/Ground truth'/r['file'])==r['GT_sha256']
 report=dict(status='COMPLETE',fit=480,validation=120,official_test=0,training_epochs=0,optimizer_steps=0,
  size=512,radius=2,scipy_version=scipy.__version__,old_cache=str(OLD),old_manifest_sha256=sha(OLD/'MANIFEST.json'),
  recipe='canonical nearest eligible core point; SciPy EDT tie policy; stable owner order; GT0 distance<=2',
  empty_fit_masks=[r['file'] for r in records if r['partition']=='fit' and r['core_points']==0],
  records=records,elapsed_seconds=time.monotonic()-started,sources={str(Path(__file__)):sha(__file__)})
 with (CACHE/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('records','sources')}))
 return report

class CollarCache:
 def __init__(self,directory=CACHE):
  self.directory=Path(directory);self.manifest=read(self.directory/'MANIFEST.json')
  if self.manifest['status']!='COMPLETE':raise ValueError('Incomplete collar cache')
  self.old=PathCache(self.manifest['old_cache'])
  if sha(self.old.directory/'MANIFEST.json')!=self.manifest['old_manifest_sha256']:raise ValueError('Canonical paths changed')
  self.records={r['file']:r for r in self.manifest['records']};self._recent=OrderedDict()
 def __getstate__(self):
  d=dict(self.__dict__);d['_recent']=OrderedDict();return d
 def get(self,name):
  if name not in self._recent:
   p=self.directory/(name+'.npz')
   if sha(p)!=self.records[name]['cache_sha256']:raise ValueError('Collar cache changed:'+name)
   with np.load(p,allow_pickle=False) as z:a={k:z[k].astype(np.int64) for k in z.files}
   paths=self.old.get(name);n=sum(len(p) for p,_ in paths)
   if len(a['counts'])!=n or a['counts'].sum()!=len(a['coords']):raise ValueError('Owner counts differ')
   if not np.array_equal(np.repeat(np.arange(n),a['counts']),a['owners']):raise ValueError('Owner order differs')
   self._recent[name]=(paths,a)
   if len(self._recent)>8:self._recent.popitem(last=False)
  self._recent.move_to_end(name)
  return self._recent[name]
if __name__=='__main__':build()

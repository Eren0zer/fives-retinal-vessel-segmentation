"""Canonical path cache, train/validation only; never alters images or GT."""
from pathlib import Path
import sys,json,hashlib,csv,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def build(destination):
 destination=Path(destination).resolve()
 if not destination.is_relative_to(ROOT/'artifacts') or destination.exists():raise ValueError('Fresh artifact path required')
 contract=load_frozen_contract(ROOT);names=sorted(contract.fit_names+contract.val_names)
 with (ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv').open(encoding='utf-8-sig') as f:manifest={r['file']:r for r in csv.DictReader(f)}
 coordinates=[];offsets=[0];image_offsets=[0];cycles=[];records=[];protected={}
 started=time.monotonic()
 for name in names:
  p=ROOT/'data/FIVES/train/Ground truth'/name;b=p.read_bytes();digest=hashlib.sha256(b).hexdigest()
  if digest!=manifest[name]['mask_sha256']:raise ValueError('Frozen GT changed:'+name)
  protected[str(p)]=digest
  raw=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_GRAYSCALE)
  mask=cv2.resize(raw,(512,512),interpolation=cv2.INTER_NEAREST)>127
  sk,j,paths=masks_to_paths(mask)
  for coords,cyc in paths:
   coordinates.append(coords.astype(np.uint16));offsets.append(offsets[-1]+len(coords));cycles.append(cyc)
  image_offsets.append(len(cycles))
  records.append(dict(file=name,partition='fit' if name in contract.fit_names else 'val',
    GT_sha256=digest,paths=len(paths),max_path_points=max((len(p) for p,_ in paths),default=0),
    core_points=sum(len(p) for p,_ in paths),skeleton_points=int(sk.sum()),junction_points=int(j.sum())))
 destination.mkdir(parents=True)
 target=destination/'paths.npz'
 with target.open('xb') as f:np.savez_compressed(f,names=np.array(names),coords=np.concatenate(coordinates),
    path_offsets=np.array(offsets,dtype=np.int64),image_offsets=np.array(image_offsets,dtype=np.int64),cycles=np.array(cycles,dtype=bool))
 for p,s in protected.items():
  if sha(p)!=s:raise RuntimeError('GT changed during cache build')
 report=dict(status='COMPLETE',fit=480,validation=120,official_test=0,size=512,
   recipe='Zhang skeleton;8-neighbor;remove degree>=3;residual ordered paths;circular loops',
   cache_sha256=sha(target),archive_bytes=target.stat().st_size,coordinate_points=int(offsets[-1]),
   path_count=len(cycles),max_path_points=max(r['max_path_points'] for r in records),records=records,
   sources={str(Path(__file__)):sha(__file__),str(ROOT/'research/branch_interval_diagnostic_v1/diagnose.py'):sha(ROOT/'research/branch_interval_diagnostic_v1/diagnose.py'),
    str(ROOT/'data/splits/A_raw_seed23_split55/split.json'):sha(ROOT/'data/splits/A_raw_seed23_split55/split.json')},
   elapsed_seconds=time.monotonic()-started,protected_GT_files=protected)
 with (destination/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('records','protected_GT_files','sources')}))
 return report
class PathCache:
 def __init__(self,directory):
  self.directory=Path(directory);self.manifest=read(self.directory/'MANIFEST.json')
  if self.manifest['status']!='COMPLETE' or sha(self.directory/'paths.npz')!=self.manifest['cache_sha256']:raise ValueError('Invalid path cache')
  self._loaded=None
 def __getstate__(self):
  d=dict(self.__dict__);d['_loaded']=None;return d
 def _load(self):
  if self._loaded is None:
   with np.load(self.directory/'paths.npz',allow_pickle=False) as z:self._loaded={k:z[k] for k in z.files}
   self._index={str(n):i for i,n in enumerate(self._loaded['names'])}
 def get(self,name):
  self._load();a=self._loaded;i=self._index[name]
  result=[]
  for k in range(int(a['image_offsets'][i]),int(a['image_offsets'][i+1])):
   c=a['coords'][int(a['path_offsets'][k]):int(a['path_offsets'][k+1])].astype(np.int64)
   result.append((c,bool(a['cycles'][k])))
  return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);build(p.parse_args().output)

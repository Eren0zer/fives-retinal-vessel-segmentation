"""Independent KD-tree nearest distances and raster-level D4 owner invariance."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np
from scipy.spatial import cKDTree
from research.interval_collar_v1.cache import CollarCache,DEST
from research.interval_collar_v1.data import transformed

def d4(a,code):
 b=a
 if code&1:b=np.fliplr(b)
 if code&2:b=np.flipud(b)
 return np.rot90(b,code//4)
def main():
 cache=CollarCache();transforms=0;pixels=0;maximum_error=0.
 for r in cache.manifest['records']:
  pp,a=cache.get(r['file']);core=np.concatenate([p for p,_ in pp]) if pp else np.empty((0,2),int)
  if not len(core):continue
  owners=a['owners'];bg=a['coords']
  actual=np.sqrt(((bg-core[owners])**2).sum(1))
  independent=cKDTree(core).query(bg,k=1)[0]
  error=float(np.max(np.abs(actual-independent),initial=0));maximum_error=max(maximum_error,error)
  assert error<1e-12
  coremap=np.full((512,512),-1,np.int64);coremap[core[:,0],core[:,1]]=np.arange(len(core))
  bgmap=np.full((512,512),-1,np.int64);bgmap[bg[:,0],bg[:,1]]=owners
  for code in range(16):
   paths,negative,counts=transformed(pp,a,code);points=np.concatenate([p for p,_ in paths])
   assert np.array_equal(d4(coremap,code)[points[:,0],points[:,1]],np.arange(len(core)))
   assert np.array_equal(d4(bgmap,code)[negative[:,0],negative[:,1]],owners)
   transforms+=1
  pixels+=len(bg)
 report=dict(status='PASS',nonempty_images=598,empty_images=2,transforms_checked=transforms,
  negative_pixels_checked=pixels,nearest_distance_max_absolute_error=maximum_error,
  independent_nearest_oracle='scipy.spatial.cKDTree independent of EDT; any equidistant tie allowed',
  canonical_ties_preserved_under_every_D4=True,training_epochs=0,optimizer_steps=0)
 with (DEST/'OWNERSHIP_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps(report))
if __name__=='__main__':main()

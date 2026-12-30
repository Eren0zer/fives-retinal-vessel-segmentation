"""Load immutable official code with three dependency imports replaced explicitly."""
from pathlib import Path
import ast,hashlib,json,importlib.util
from functools import lru_cache
import numpy as np,torch
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def cpu_exact_edt(img):
 # MONAI expects [channels,H,W]; upstream supplies the batch as independent channels.
 if img.ndim!=3:raise ValueError('Only independent2D images [N,H,W] supported')
 array=img.detach().cpu().numpy()
 if not np.isin(array,[0,1]).all():raise ValueError('Binary geometry required')
 values=np.stack([ndi.distance_transform_edt(a) for a in array])
 return torch.from_numpy(values).to(img.device)

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@lru_cache(maxsize=2)
def _load_reference(double_test=False):
 snapshot=json.loads((HERE/'UPSTREAM_SNAPSHOT.json').read_text(encoding='utf-8'))
 if snapshot['commit']!='e794eba2f2a05f61f6861920e204805470599b46':raise ValueError('Unapproved official version')
 for r in snapshot['files']:
  if sha(HERE/'vendor'/r['path'])!=r['sha256']:raise ValueError('Official source changed:'+r['path'])
 topology=module('_fives_cbdice_official_topology',HERE/'vendor/loss/skeletonize.py')
 morphological=module('_fives_cbdice_official_morphological',HERE/'vendor/loss/soft_skeleton.py')
 source=HERE/'vendor/loss/cbdice_loss.py';tree=ast.parse(source.read_text(encoding='utf-8'))
 substitutions={'monai.transforms','nnunetv2.training.loss.skeletonize','nnunetv2.training.loss.soft_skeleton'}
 removed=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module in substitutions]
 if len(removed)!=3:raise ValueError('Expected exactly3 dependency import substitutions')
 tree.body=[n for n in tree.body if n not in removed]
 namespace=dict(__name__='_fives_cbdice_pinned_reference',torch=torch,distance_transform_edt=cpu_exact_edt,
  Skeletonize=topology.Skeletonize,SoftSkeletonize=morphological.SoftSkeletonize)
 exec(compile(ast.fix_missing_locations(tree),str(source),'exec'),namespace)
 if double_test:
  # Official indexed assignment rejects mixed float64/float32. Test-only equivalent.
  # Runtime float32 training keeps the untouched upstream combine_tensors function.
  def combine_double(A,B,C):
   ac=A*C;bc=B*C
   return torch.where((A!=0)&(B==0),ac.to(bc.dtype),bc)
  namespace['combine_tensors']=combine_double
 return namespace,topology.Skeletonize,morphological.SoftSkeletonize

def load_official():return _load_reference(False)
def load_double_testing():return _load_reference(True)

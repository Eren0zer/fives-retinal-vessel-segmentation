"""Exploratory binary topology endpoints; no anatomical certainty claim."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

def topology_endpoints(prediction,ground_truth):
 p=np.asarray(prediction);g=np.asarray(ground_truth)
 if p.shape!=g.shape or p.ndim!=2 or not np.isin(p,[0,1]).all() or not np.isin(g,[0,1]).all():
  raise ValueError('Matched2D binary masks required')
 p=p.astype(bool);g=g.astype(bool);structure=np.ones((3,3),bool)
 gl,gb0=ndi.label(g,structure);_,pb0=ndi.label(p,structure)
 fp_labels,nfp=ndi.label(p & ~g,structure)
 merges=0;excess=0
 for i,slice_ in enumerate(ndi.find_objects(fp_labels),1):
  if slice_ is None:continue
  y,x=slice_;ys=slice(max(0,y.start-1),min(g.shape[0],y.stop+1));xs=slice(max(0,x.start-1),min(g.shape[1],x.stop+1))
  component=fp_labels[ys,xs]==i
  contact=ndi.binary_dilation(component,structure=structure)
  touched=np.unique(gl[ys,xs][contact]);k=int(np.count_nonzero(touched))
  if k>=2:merges+=1;excess+=k-1
 gb1=int(gb0-euler_number(g,connectivity=2));pb1=int(pb0-euler_number(p,connectivity=2))
 return dict(fp_component_merge_proxy=merges,fp_minimum_merge_excess=excess,
   GT_components=int(gb0),prediction_components=int(pb0),component_count_abs_error=abs(int(gb0)-int(pb0)),
   GT_holes=gb1,prediction_holes=pb1,hole_count_abs_error=abs(gb1-pb1))
def synthetic_checks():
 g=np.zeros((12,12),bool);g[2:10,2]=1;g[2:10,8]=1
 p=g.copy();p[6,3:8]=1
 a=topology_endpoints(p,g)
 assert a['fp_component_merge_proxy']==1 and a['component_count_abs_error']==1
 p=g.copy();p[0,11]=1
 assert topology_endpoints(p,g)['fp_component_merge_proxy']==0
 g=np.zeros((12,12),bool);g[2:10,2]=1;g[2:10,8]=1;g[9,2:9]=1
 p=g.copy();p[2,3:8]=1
 a=topology_endpoints(p,g)
 assert a['fp_component_merge_proxy']==0 and a['prediction_holes']==1 and a['GT_holes']==0
 p=g.copy();p[6,2]=0
 assert topology_endpoints(p,g)['fp_component_merge_proxy']==0
 assert topology_endpoints(np.zeros((4,4)),np.zeros((4,4)))['component_count_abs_error']==0
 try:topology_endpoints(np.ones((2,2))*.5,np.zeros((2,2)))
 except ValueError:pass
 else:raise AssertionError('Nonbinary accepted')
 return dict(status='PASS',cases=6,limitation='FP merge proxy detects connections between distinct GT components only;within-component shortcuts can be missed. Betti-count errors do not spatially localize errors.')

"""Absolute BCE on paired or independently mined branch-window collars."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from research.branch_interval_v1.objective import PathBatch,pack_paths
from utils.losses import DiceLoss
ARMS=('coupled_interval_collar','decoupled_interval_collar')

@dataclass(frozen=True)
class CollarBatch:
 paths: PathBatch
 point_map: torch.Tensor
 background: torch.Tensor
 counts: torch.Tensor
 def to(self,device):
  return CollarBatch(self.paths.to(device),self.point_map.to(device),self.background.to(device),self.counts.to(device))

def pack_collars(samples,shape):
 # Each sample: (ordered paths, owner-sorted background coordinates, per-core counts).
 paths=pack_paths([s[0] for s in samples],shape);n,h,w=shape
 pointmap=np.zeros(tuple(paths.indices.shape),np.int64);background=[];counts=[];offset=0;row=0
 for image,(pp,bg,cc) in enumerate(samples):
  cc=np.asarray(cc,dtype=np.int64);bg=np.asarray(bg,dtype=np.int64)
  if len(cc)!=sum(len(p) for p,_ in pp) or int(cc.sum())!=len(bg) or (cc<0).any():raise ValueError('Bad collar counts')
  if bg.shape!=(len(bg),2) or (bg<0).any() or (bg[:,0]>=h).any() or (bg[:,1]>=w).any():raise ValueError('Bad background coordinate')
  for p,_ in pp:
   pointmap[row,:len(p)]=np.arange(offset,offset+len(p));pointmap[row,len(p):]=offset
   offset+=len(p);row+=1
  background.append(image*h*w+bg[:,0]*w+bg[:,1]);counts.append(cc)
 return CollarBatch(paths,torch.from_numpy(pointmap),torch.from_numpy(np.concatenate(background) if background else np.empty(0,np.int64)),
  torch.from_numpy(np.concatenate(counts) if counts else np.empty(0,np.int64)))

def window_values(values,paths,window):
 width=torch.minimum(paths.lengths,torch.full_like(paths.lengths,window))
 counts=torch.where(paths.lengths<window,torch.ones_like(paths.lengths),
  torch.where(paths.cycles,paths.lengths,paths.lengths-window+1))
 starts=torch.arange(int(counts.max()),device=values.device)[None,:].expand(len(values),-1)
 ext=torch.arange(values.shape[1]+window-1,device=values.device)[None,:].expand(len(values),-1)
 wrapped=ext.remainder(paths.lengths[:,None])
 perpath=values.gather(1,wrapped)
 prefix=torch.cat((torch.zeros_like(perpath[:,:1]),perpath.cumsum(1)),1)
 sums=prefix.gather(1,starts+width[:,None])-prefix.gather(1,starts)
 return sums,width,counts,starts

def collar_risk(logits,metadata,arm,window=8,rho=.25):
 p=metadata.paths
 if arm not in ARMS or type(window) is not int or window<1 or not 0<rho<=1:raise ValueError('Bad collar settings')
 if logits.ndim!=4 or logits.shape[1]!=1 or (logits.shape[0],*logits.shape[2:])!=p.shape:raise ValueError('Logit shape mismatch')
 if logits.device!=p.indices.device:raise ValueError('Metadata device mismatch')
 z=logits if logits.dtype==torch.float64 else logits.float()
 if p.lengths.numel()==0:return z.sum()*0
 flat=z.reshape(-1)
 a_sums,width,counts,starts=window_values(F.softplus(-flat)[p.indices],p,window)
 A=a_sums/width[:,None]
 # One segmented sum per core point avoids duplicated loss evaluations per overlapping window.
 negatives=F.softplus(flat[metadata.background])
 if metadata.background.numel():
  per_core=torch.segment_reduce(negatives,'sum',lengths=metadata.counts)
 else:per_core=torch.zeros_like(metadata.counts,dtype=z.dtype)+z.sum()*0
 b_sums,_,_,_=window_values(per_core[metadata.point_map],p,window)
 b_counts,_,_,_=window_values(metadata.counts.to(z.dtype)[metadata.point_map],p,window)
 B=b_sums/b_counts.clamp_min(1)
 valid=starts<counts[:,None];k=torch.ceil(counts.to(z.dtype)*rho).long().clamp_min(1)
 orderA=torch.argsort(A.detach().masked_fill(~valid,float('-inf')),dim=1,descending=True,stable=True)
 take=starts<k[:,None]
 selectedA=A.gather(1,orderA).masked_fill(~take,0).sum(1)/k
 orderB=orderA if arm==ARMS[0] else torch.argsort(B.detach().masked_fill(~valid,float('-inf')),dim=1,descending=True,stable=True)
 selectedB=B.gather(1,orderB).masked_fill(~take,0).sum(1)/k
 perbranch=selectedA+selectedB
 image_sum=torch.zeros(p.shape[0],device=z.device,dtype=z.dtype).scatter_add(0,p.owners,perbranch)
 image_count=torch.zeros_like(image_sum).scatter_add(0,p.owners,torch.ones_like(perbranch))
 return (image_sum/image_count.clamp_min(1)).mean()

class CollarObjective(nn.Module):
 def __init__(self,arm,coefficient=.005,window=8,rho=.25):
  super().__init__()
  if arm not in ARMS or not math.isfinite(coefficient) or coefficient<0:raise ValueError('Invalid objective')
  self.arm=arm;self.coefficient=float(coefficient);self.window=window;self.rho=rho;self.dice=DiceLoss()
 def forward(self,logits,target,paths):
  if logits.shape!=target.shape:raise ValueError('Target/logit shapes differ')
  base=.5*self.dice(logits,target)+.5*F.binary_cross_entropy_with_logits(logits,target)
  extra=collar_risk(logits,paths,self.arm,self.window,self.rho)
  return dict(total=base+self.coefficient*extra,base=base,extra=extra)

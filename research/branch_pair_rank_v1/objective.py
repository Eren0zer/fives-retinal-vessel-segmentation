"""Branch-balanced pairwise output-logit ranking; immutable training-only pairs."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from research.branch_interval_v1.objective import pack_paths,transform_paths
from utils.losses import DiceLoss

@dataclass(frozen=True)
class PairBatch:
 positive:torch.Tensor
 negative:torch.Tensor
 lengths:torch.Tensor
 owners:torch.Tensor
 shape:tuple
 def to(self,device):
  return PairBatch(self.positive.to(device),self.negative.to(device),self.lengths.to(device),self.owners.to(device),self.shape)

def pack_pairs(images,shape):
 positive=pack_paths([[(p,c) for p,n,c in paths] for paths in images],shape)
 negative=np.zeros(tuple(positive.indices.shape),dtype=np.int64)
 row=0;n,h,w=shape
 for owner,paths in enumerate(images):
  for p,bg,cycle in paths:
   bg=np.asarray(bg)
   if bg.shape!=np.asarray(p).shape or not np.issubdtype(bg.dtype,np.integer):raise ValueError('Paired coordinate shape/type mismatch')
   if (bg<0).any() or (bg[:,0]>=h).any() or (bg[:,1]>=w).any():raise ValueError('Background outside image')
   flat=owner*h*w+bg[:,0]*w+bg[:,1]
   negative[row,:len(flat)]=flat;negative[row,len(flat):]=flat[0];row+=1
 return PairBatch(positive.indices,torch.from_numpy(negative),positive.lengths,positive.owners,shape)

def transform_pairs(paths,height,width,horizontal=False,vertical=False,rotation=0):
 result=[]
 for pos,neg,cycle in paths:
  a=transform_paths([(pos,cycle)],height,width,horizontal,vertical,rotation)[0][0]
  # Background coordinates need not form an adjacent path; transformation only.
  b=np.asarray(neg,dtype=np.int64).copy()
  if horizontal:b[:,1]=width-1-b[:,1]
  if vertical:b[:,0]=height-1-b[:,0]
  hh,ww=height,width
  for _ in range(rotation):b=np.column_stack((ww-1-b[:,1],b[:,0]));hh,ww=ww,hh
  result.append((a,b,cycle))
 return result

def paired_risk(logits,paths,rho=.25,margin=1.,kind='rank'):
 if logits.ndim!=4 or logits.shape[1]!=1 or tuple((logits.shape[0],*logits.shape[2:]))!=paths.shape:raise ValueError('Pair/logit dimensions differ')
 if not 0<rho<=1 or not math.isfinite(margin) or margin<0 or kind not in ('rank','paired_bce'):raise ValueError('Invalid paired-risk settings')
 if paths.positive.device!=logits.device or paths.negative.device!=logits.device:raise ValueError('Pair/device mismatch')
 z=logits if logits.dtype==torch.float64 else logits.float()
 if paths.lengths.numel()==0:return z.sum()*0
 fg=z.reshape(-1)[paths.positive];bg=z.reshape(-1)[paths.negative]
 e=F.softplus(margin+bg-fg) if kind=='rank' else .5*(F.softplus(-fg)+F.softplus(bg))
 positions=torch.arange(e.shape[1],device=z.device)[None,:]
 ranked=e.masked_fill(positions>=paths.lengths[:,None],float('-inf')).sort(dim=1,descending=True).values
 k=torch.ceil(paths.lengths.to(z.dtype)*rho).long().clamp_min(1)
 take=torch.arange(ranked.shape[1],device=z.device)[None,:]<k[:,None]
 branch=ranked.masked_fill(~take,0).sum(1)/k
 total=torch.zeros(paths.shape[0],device=z.device,dtype=z.dtype).scatter_add(0,paths.owners,branch)
 counts=torch.zeros_like(total).scatter_add(0,paths.owners,torch.ones_like(branch))
 return (total/counts.clamp_min(1)).mean()

class PairObjective(nn.Module):
 def __init__(self,coefficient=.005,rho=.25,margin=1.):
  super().__init__();self.coefficient=float(coefficient);self.rho=float(rho);self.margin=float(margin);self.dice=DiceLoss()
  if not math.isfinite(self.coefficient) or self.coefficient<0:raise ValueError('Invalid coefficient')
 def forward(self,z,target,paths=None):
  if z.shape!=target.shape or z.ndim!=4 or z.shape[1]!=1:raise ValueError('Matched N1HW required')
  base=.5*self.dice(z,target)+.5*F.binary_cross_entropy_with_logits(z,target)
  if self.coefficient==0:extra=z.sum()*0
  else:
   if paths is None:raise ValueError('Pair metadata required')
   if paths.lengths.numel():
    y=target.reshape(-1)
    if not (y[paths.positive]>.5).all().item() or not (y[paths.negative]<.5).all().item():raise ValueError('Pair labels do not match transformed GT')
   extra=paired_risk(z,paths,self.rho,self.margin)
  return dict(total=base+self.coefficient*extra,base=base,extra=extra)

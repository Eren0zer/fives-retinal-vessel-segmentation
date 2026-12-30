"""Isolated section objectives; no training launcher or optimizer steps."""
from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from utils.losses import DiceLoss

ARMS=("section_bce","section_mass","section_cumulative")

@dataclass(frozen=True)
class SectionBatch:
    indices: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    shape: tuple
    def to(self,device):
        return SectionBatch(self.indices.to(device),self.labels.to(device),self.weights.to(device),self.shape)

def pack_sections(samples,shape):
    n,h,w=shape
    if n!=len(samples) or min(n,h,w)<1:raise ValueError("Bad batch shape")
    indices=[];labels=[];weights=[]
    for owner,sample in enumerate(samples):
        coords=np.asarray(sample["coords"]);ys=np.asarray(sample["labels"]);branch=np.asarray(sample["branch"])
        if coords.shape!=(len(branch),9,2) or ys.shape!=(len(branch),9):raise ValueError("Bad section dimensions")
        if not np.issubdtype(coords.dtype,np.integer) or not np.issubdtype(branch.dtype,np.integer):raise ValueError("Integer metadata required")
        if (coords<0).any() or (coords[:,:,0]>=h).any() or (coords[:,:,1]>=w).any() or (branch<0).any():raise ValueError("Metadata out of bounds")
        if not ((ys==0)|(ys==1)).all():raise ValueError("Binary section targets required")
        if len(branch):
            if not ((ys.sum(1)>0)&(ys.sum(1)<9)).all():raise ValueError("Both classes required in every section")
            unique,inverse,counts=np.unique(branch,return_inverse=True,return_counts=True)
            indices.append(owner*h*w+coords[:,:,0]*w+coords[:,:,1])
            labels.append(ys)
            weights.append(1.0/(n*len(unique)*counts[inverse]))
    return SectionBatch(torch.from_numpy(np.concatenate(indices).astype(np.int64) if indices else np.empty((0,9),np.int64)),
        torch.from_numpy(np.concatenate(labels).astype(np.float32) if labels else np.empty((0,9),np.float32)),
        torch.from_numpy(np.concatenate(weights).astype(np.float32) if weights else np.empty(0,np.float32)),tuple(shape))

def cumulative_values(prob,target):
    if prob.shape!=target.shape or prob.ndim!=2 or prob.shape[1]!=9:raise ValueError("Nine-point matched sections required")
    e=prob-target
    left=e.cumsum(1).abs().sum(1)
    right=e.flip(1).cumsum(1).abs().sum(1)
    return (left+right)/(18*target.sum(1).clamp_min(1))

def section_extra(logits,metadata,arm):
    if arm not in ARMS:raise ValueError("Unknown arm")
    if logits.ndim!=4 or logits.shape[1]!=1 or tuple((logits.shape[0],*logits.shape[2:]))!=metadata.shape:raise ValueError("Metadata/logit mismatch")
    if logits.device!=metadata.indices.device:raise ValueError("Device mismatch")
    z=logits if logits.dtype==torch.float64 else logits.float()
    if not metadata.indices.numel():return z.sum()*0
    section=z.reshape(-1)[metadata.indices]
    y=metadata.labels.to(z.dtype);mass=y.sum(1)
    if arm=="section_cumulative":
        values=cumulative_values(section.sigmoid(),y)
    elif arm=="section_mass":
        values=(section.sigmoid()-y).sum(1).abs()/mass
    else:
        values=.5*((y*F.softplus(-section)).sum(1)/mass+
                   ((1-y)*F.softplus(section)).sum(1)/(9-mass))
    return (values*metadata.weights.to(z.dtype)).sum()

class SectionObjective(nn.Module):
    def __init__(self,arm,coefficient=.01):
        super().__init__()
        if arm not in ARMS or not math.isfinite(coefficient) or coefficient<0:raise ValueError("Bad arm/coefficient")
        self.arm=arm;self.coefficient=float(coefficient);self.dice=DiceLoss()
    def forward(self,z,y,metadata=None):
        if z.shape!=y.shape or z.ndim!=4 or z.shape[1]!=1:raise ValueError("Expected matched N1HW")
        base=.5*self.dice(z,y)+.5*F.binary_cross_entropy_with_logits(z,y)
        if self.coefficient==0:extra=z.sum()*0
        else:
            if metadata is None:raise ValueError("Section metadata required")
            extra=section_extra(z,metadata,self.arm)
        return {"base":base,"extra":extra,"total":base+self.coefficient*extra}

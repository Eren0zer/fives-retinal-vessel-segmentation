"""Experimental loss primitives only: no training loop or checkpoint mutation."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from utils.losses import DiceLoss
from utils.soft_cldice import soft_skel

@dataclass(frozen=True)
class PathBatch:
    indices: torch.Tensor
    lengths: torch.Tensor
    cycles: torch.Tensor
    owners: torch.Tensor
    shape: tuple
    def to(self,device):
        return PathBatch(self.indices.to(device),self.lengths.to(device),
                         self.cycles.to(device),self.owners.to(device),self.shape)

def transform_paths(paths,height,width,horizontal=False,vertical=False,rotation=0):
    if not isinstance(rotation,int) or rotation not in (0,1,2,3):
        raise ValueError('Expected rot90 count0..3')
    transformed=[]
    for coords,cycle in paths:
        c=np.array(coords,dtype=np.int64,copy=True)
        if horizontal:c[:,1]=width-1-c[:,1]
        if vertical:c[:,0]=height-1-c[:,0]
        hh,ww=height,width
        for _ in range(rotation):
            c=np.column_stack((ww-1-c[:,1],c[:,0]))
            hh,ww=ww,hh
        transformed.append((c,cycle))
    return transformed

def pack_paths(images,shape):
    n,h,w=shape
    if n!=len(images) or h<1 or w<1:raise ValueError('Path/image shape differs')
    allpaths=[]
    for owner,paths in enumerate(images):
        for coords,cycle in paths:
            c=np.asarray(coords)
            if c.ndim!=2 or c.shape[1]!=2 or len(c)==0 or not np.issubdtype(c.dtype,np.integer):
                raise ValueError('Expected nonempty integer [length,2] coordinates')
            if (c[:,0]<0).any() or (c[:,0]>=h).any() or (c[:,1]<0).any() or (c[:,1]>=w).any():
                raise ValueError('Coordinate outside image')
            if len(np.unique(c,axis=0))!=len(c):raise ValueError('Duplicate point in path')
            if len(c)>1 and (np.max(np.abs(np.diff(c,axis=0)),axis=1)>1).any():
                raise ValueError('Nonadjacent path')
            if cycle and (len(c)<3 or np.max(np.abs(c[0]-c[-1]))>1):
                raise ValueError('Invalid closed path')
            allpaths.append((owner,c.astype(np.int64),bool(cycle)))
    maximum=max((len(c) for _,c,_ in allpaths),default=0)
    indices=np.zeros((len(allpaths),maximum),np.int64)
    lengths=[];cycles=[];owners=[]
    for index,(owner,c,cycle) in enumerate(allpaths):
        flat=owner*h*w+c[:,0]*w+c[:,1]
        indices[index,:len(c)]=flat
        indices[index,len(c):]=flat[0]
        lengths.append(len(c));cycles.append(cycle);owners.append(owner)
    return PathBatch(torch.from_numpy(indices),torch.tensor(lengths,dtype=torch.long),
                     torch.tensor(cycles,dtype=torch.bool),torch.tensor(owners,dtype=torch.long),(n,h,w))

def from_masks(masks):
    if isinstance(masks,torch.Tensor):a=masks.detach().cpu().numpy()
    else:a=np.asarray(masks)
    if a.ndim==4 and a.shape[1]==1:a=a[:,0]
    if a.ndim!=3 or not ((a==0)|(a==1)).all():raise ValueError('Binary [N,1,H,W] masks required')
    return pack_paths([masks_to_paths(x.astype(bool))[2] for x in a],a.shape)

def branch_risk(logits,paths,kind='interval',window=8,rho=.25):
    if logits.ndim!=4 or logits.shape[1]!=1 or tuple((logits.shape[0],*logits.shape[2:]))!=paths.shape:
        raise ValueError('Expected matched single-channel logits')
    if kind not in ('interval','point') or type(window) is not int or window<1 or not 0<rho<=1:
        raise ValueError('Invalid branch-risk settings')
    if logits.device!=paths.indices.device:raise ValueError('Path metadata and logits devices differ')
    # Float32 under AMP; retain double for numerical differentiation.
    z=logits if logits.dtype==torch.float64 else logits.float()
    if paths.lengths.numel()==0:return z.sum()*0
    e=F.softplus(-z.reshape(-1))[paths.indices]
    positions=torch.arange(e.shape[1],device=e.device)[None,:]
    if kind=='point':
        values=e
        counts=paths.lengths
    else:
        width=torch.minimum(paths.lengths,torch.full_like(paths.lengths,window))
        counts=torch.where(paths.lengths<window,torch.ones_like(paths.lengths),
                           torch.where(paths.cycles,paths.lengths,paths.lengths-window+1))
        starts=torch.arange(int(counts.max()),device=e.device)[None,:].expand(len(e),-1)
        # Append circular prefix; for linear/short paths extra windows are masked.
        # Wrap each path at its own length; extra linear windows are masked.
        extpos=torch.arange(e.shape[1]+window-1,device=e.device)[None,:].expand(len(e),-1)
        wrapped=extpos.remainder(paths.lengths[:,None])
        perpath=e.gather(1,wrapped)
        prefix=torch.cat((torch.zeros_like(perpath[:,:1]),perpath.cumsum(1)),dim=1)
        values=(prefix.gather(1,starts+width[:,None])-prefix.gather(1,starts))/width[:,None]
        positions=starts
    valid=positions<counts[:,None]
    ranked=values.masked_fill(~valid,float('-inf')).sort(dim=1,descending=True).values
    k=torch.ceil(counts.to(z.dtype)*rho).long().clamp_min(1)
    take=torch.arange(ranked.shape[1],device=z.device)[None,:]<k[:,None]
    selected=ranked.masked_fill(~take,0)
    perbranch=selected.sum(1)/k
    image_sum=torch.zeros(paths.shape[0],device=z.device,dtype=z.dtype).scatter_add(0,paths.owners,perbranch)
    image_count=torch.zeros_like(image_sum).scatter_add(0,paths.owners,torch.ones_like(perbranch))
    return (image_sum/image_count.clamp_min(1)).mean()

def clce_official_binary(logits,target,iterations=3):
    """Binary equivalent of official retina clCELoss (image mean, online soft GT).
    Official source: cesaracebes/centerline_CE, commit952a7c414ac386ed80f8f05ea920d763619b4086,
    retina_experiments/utils/loss_factory.py (Apache2.0).
    Map z -> two logits [0,z]. No skeleton-mass normalization or channel slicing.
    """
    if logits.shape!=target.shape or logits.ndim!=4 or logits.shape[1]!=1:
        raise ValueError('Matched binary [N,1,H,W] required')
    z=logits if logits.dtype==torch.float64 else logits.float()
    y=target.to(z.dtype)
    ce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    predicted_skeleton=soft_skel(z.sigmoid(),iterations)
    target_skeleton=soft_skel(y,iterations)
    return (ce*predicted_skeleton).mean()+(ce*target_skeleton).mean()

class ExperimentalObjective(nn.Module):
    def __init__(self,arm,coefficient=None,window=8,rho=.25):
        super().__init__()
        if arm not in ('baseline','clce','branch_point','branch_interval'):
            raise ValueError('Unknown objective arm')
        self.arm=arm;self.window=window;self.rho=rho
        self.coefficient=float((0 if arm=='baseline' else 1. if arm=='clce' else 0.005) if coefficient is None else coefficient)
        if not math.isfinite(self.coefficient) or self.coefficient<0:raise ValueError('Invalid coefficient')
        self.dice=DiceLoss()
    def forward(self,logits,target,paths=None):
        if logits.shape!=target.shape or logits.ndim!=4 or logits.shape[1]!=1:
            raise ValueError('Expected matched single-channel logits/target')
        base=.5*self.dice(logits,target)+.5*F.binary_cross_entropy_with_logits(logits,target)
        if self.arm=='baseline' or self.coefficient==0:
            extra=logits.sum()*0
        elif self.arm=='clce':extra=clce_official_binary(logits,target)
        else:
            if paths is None:raise ValueError('Path metadata required')
            extra=branch_risk(logits,paths,'point' if self.arm=='branch_point' else 'interval',self.window,self.rho)
        return dict(total=base+self.coefficient*extra,base=base,extra=extra)

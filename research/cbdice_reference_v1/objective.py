"""Binary matched-protocol cbDice adapter, fixed published alpha=beta=1."""
import torch
from torch import nn
import torch.nn.functional as F
from utils.losses import DiceLoss
from research.cbdice_reference_v1.official import load_official,load_double_testing

class CbDiceObjective(nn.Module):
 def __init__(self,coefficient=.25):
  super().__init__()
  if coefficient!=.25:raise ValueError('Fixed paper alpha=beta=1; no coefficient tuning')
  self.coefficient=.25;self.dice=DiceLoss()
  official,_,_=load_official()
  self.core=official['SoftcbDiceLoss'](iter_=10,smooth=.001)
  test_only,_,_=load_double_testing()
  self.double_core=test_only['SoftcbDiceLoss'](iter_=10,smooth=.001)
 def forward(self,logits,target,paths=None):
  if logits.shape!=target.shape or logits.ndim!=4 or logits.shape[1]!=1:raise ValueError('Matched [N,1,H,W] binary logits/GT required')
  with torch.autocast(device_type=logits.device.type,enabled=False):
   z=logits if logits.dtype==torch.float64 else logits.float()
   y=target.to(z.dtype)
   # Keep the upstream2-channel softmax to [0,z], without adding any model parameters.
   core=self.double_core if z.dtype==torch.float64 else self.core
   raw=core(torch.cat((torch.zeros_like(z),z),dim=1),y,t_skeletonize_flage=True)
   cb=1+raw
   dice=self.dice(z,y);ce=F.binary_cross_entropy_with_logits(z,y)
   base=.5*ce+.5*dice
   total=.5*ce+.25*dice+.25*cb
  return dict(total=total,base=base,extra=cb)

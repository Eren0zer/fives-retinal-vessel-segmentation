"""Full comparison objectives;SCNP joint follows paper section4.1."""
import torch
import torch.nn.functional as F
from torch import nn
from research.branch_interval_v1.objective import ExperimentalObjective

def scnp_logits(logits,target,window=3):
 if logits.shape!=target.shape or logits.ndim!=4 or logits.shape[1]!=1 or window%2!=1 or window<1:
  raise ValueError('Matched single-channel logits and odd window required')
 z=logits if logits.dtype==torch.float64 else logits.float()
 y=target.bool();pad=window//2
 # Every pixel has at least itself as a same-class neighbor.
 low=-F.max_pool2d(-z.masked_fill(~y,float('inf')),window,1,pad)
 high=F.max_pool2d(z.masked_fill(y,float('-inf')),window,1,pad)
 return torch.where(y,low,high)

class FullObjective(nn.Module):
 def __init__(self,arm,coefficient=None,window=8,rho=.25):
  super().__init__();self.arm=arm
  if arm=='scnp_joint':
   if coefficient not in (None,1,1.):raise ValueError('Fixed SCNP joint coefficient1')
   self.core=ExperimentalObjective('baseline');self.coefficient=1.
  else:
   self.core=ExperimentalObjective(arm,coefficient,window,rho);self.coefficient=self.core.coefficient
 def forward(self,logits,target,paths=None):
  if self.arm!='scnp_joint':return self.core(logits,target,paths)
  base=self.core(logits,target)['base']
  penalized=self.core(scnp_logits(logits,target),target)['base']
  return dict(total=base+penalized,base=base,extra=penalized)

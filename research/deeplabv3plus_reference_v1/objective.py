"""Exact archived plain QualityObjective segmentation arithmetic; no added loss."""
import torch
from torch import nn
from utils.losses import DiceLoss
class PlainObjective(nn.Module):
 def __init__(self):
  super().__init__();self.dice=DiceLoss();self.bce=nn.BCEWithLogitsLoss()
 def forward(self,logits,target,paths=None):
  if logits.shape!=target.shape or logits.ndim!=4 or logits.shape[1]!=1:raise ValueError('Matched single-logit BCHW required')
  base=.5*self.dice(logits,target)+.5*self.bce(logits,target)
  # Do not add logits.sum()*0: its half-precision reduction can overflow.
  return dict(total=base,base=base,extra=base.new_zeros(()))

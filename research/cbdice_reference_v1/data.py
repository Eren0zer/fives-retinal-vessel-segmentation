"""Frozen rawRGB loader with no GT preprocessing or path-cache dependency."""
from dataclasses import dataclass
from torch.utils.data._utils.collate import default_collate
from research.quality_conditioning_v1.integration_v1.data_adapter import frozen_loaders

@dataclass(frozen=True)
class UnusedMetadata:
 def to(self,device):return self

def collate(samples):
 batch=default_collate(samples);batch['paths']=UnusedMetadata();return batch

def loaders(cfg,pin_memory=True):
 contract,fit,val=frozen_loaders(cfg)
 # Only collate metadata changes; image/mask transforms, sampler and generators remain frozen.
 for loader in (fit,val):
  loader.collate_fn=collate;loader.pin_memory=pin_memory
 return contract,fit,val

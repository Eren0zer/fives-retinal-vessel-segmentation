"""Metadata-only loader extension; inherits frozen image/mask/RNG behavior."""
import copy
from pathlib import Path
import torch
from torch.utils.data import DataLoader,SubsetRandomSampler
from torch.utils.data._utils.collate import default_collate
from research.quality_conditioning_v1.integration_v1.data_adapter import QualityFIVES
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.branch_interval_v1.objective import transform_paths
from research.interval_collar_v1.cache import CollarCache,ROOT,CACHE
from research.interval_collar_v1.objective import pack_collars
from utils.split_manifest import manifest_indices

def transformed(paths,a,code,h=512,w=512):
 pp=transform_paths(paths,h,w,bool(code&1),bool(code&2),int(code)//4)
 bg=transform_paths([(a['coords'],False)],h,w,bool(code&1),bool(code&2),int(code)//4)[0][0]
 return pp,bg,a['counts'].copy()

class CollarFIVES(QualityFIVES):
 def __init__(self,cfg,images,masks,contract,cache,mode='train'):
  super().__init__(cfg,images,masks,contract,mode);self.collar_cache=cache
 def __getitem__(self,index):
  item=super().__getitem__(index);paths,a=self.collar_cache.get(item['file'])
  item['paths']=transformed(paths,a,item['geometry']);return item

def collate(batch):
 values=default_collate([{k:v for k,v in x.items() if k!='paths'} for x in batch])
 values['paths']=pack_collars([x['paths'] for x in batch],(len(batch),*values['mask'].shape[-2:]))
 return values

def loaders(cfg,cache_dir=CACHE,pin_memory=True):
 contract=load_frozen_contract(ROOT);folder=ROOT/'data/FIVES/train'
 images=sorted(str(p) for p in (folder/'Original').glob('*.png'));masks=sorted(str(p) for p in (folder/'Ground truth').glob('*.png'))
 manifest_indices(images,masks,cfg,verify_content=True)
 dataset=CollarFIVES(cfg,images,masks,contract,CollarCache(cache_dir))
 index={Path(p).name:i for i,p in enumerate(images)};validation=copy.copy(dataset);validation.mode='val'
 def make(ds,members,seed,sampler_seed):
  return DataLoader(ds,batch_size=cfg.batch_size,
   sampler=SubsetRandomSampler([index[n] for n in members],generator=torch.Generator().manual_seed(sampler_seed)),
   drop_last=True,num_workers=cfg.num_workers,pin_memory=pin_memory,
   generator=torch.Generator().manual_seed(seed),persistent_workers=False,collate_fn=collate)
 return contract,make(dataset,contract.fit_names,cfg.seed+2,cfg.seed+1),make(validation,contract.val_names,57,56)

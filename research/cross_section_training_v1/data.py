"""Production section metadata wrapper; image/GT/geometry code is unchanged."""
from pathlib import Path
import copy
import numpy as np,torch
from torch.utils.data import DataLoader,SubsetRandomSampler
from torch.utils.data._utils.collate import default_collate
from research.quality_conditioning_v1.integration_v1.data_adapter import QualityFIVES
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.cross_section_preflight_v1_2026_12_02.geometry import ROOT,SectionCache,transform_coords
from research.cross_section_preflight_v1_2026_12_02.objective import pack_sections
from utils.split_manifest import manifest_indices

def empty_sections():
    return dict(coords=np.empty((0,9,2),np.int64),labels=np.empty((0,9),np.float32),branch=np.empty(0,np.int32))

class SectionFIVES(QualityFIVES):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.section_cache=SectionCache()
    def __getitem__(self,index):
        item=super().__getitem__(index)
        if self.mode=="train":
            meta=self.section_cache.get(item["file"])
            item["paths"]=dict(meta,coords=transform_coords(meta["coords"],512,512,item["geometry"]))
        else:
            # Validation is the unchanged base objective. No validation-derived section selection.
            item["paths"]=empty_sections()
        return item

def collate(samples):
    sections=[s["paths"] for s in samples]
    batch=default_collate([{k:v for k,v in s.items() if k!="paths"} for s in samples])
    batch["paths"]=pack_sections(sections,(len(samples),*batch["mask"].shape[-2:]))
    return batch

def loaders(cfg,pin_memory=True):
    contract=load_frozen_contract(ROOT);folder=ROOT/"data/FIVES/train"
    images=sorted(str(p) for p in (folder/"Original").glob("*.png"))
    masks=sorted(str(p) for p in (folder/"Ground truth").glob("*.png"))
    manifest_indices(images,masks,cfg,verify_content=True)
    dataset=SectionFIVES(cfg,images,masks,contract,mode="train")
    validation=copy.copy(dataset);validation.mode="val"
    index={Path(p).name:i for i,p in enumerate(images)}
    def make(ds,names,sampler_seed,worker_seed):
        return DataLoader(ds,batch_size=cfg.batch_size,sampler=SubsetRandomSampler([index[n] for n in names],generator=torch.Generator().manual_seed(sampler_seed)),
          drop_last=True,num_workers=cfg.num_workers,pin_memory=pin_memory,persistent_workers=False,
          generator=torch.Generator().manual_seed(worker_seed),collate_fn=collate)
    return contract,make(dataset,contract.fit_names,cfg.seed+1,cfg.seed+2),make(validation,contract.val_names,56,57)

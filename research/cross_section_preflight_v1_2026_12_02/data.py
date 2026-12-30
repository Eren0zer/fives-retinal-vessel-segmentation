"""Fit-only attachment preserving the archived loader RNG and tensors."""
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader,SubsetRandomSampler
from torch.utils.data._utils.collate import default_collate
from research.quality_conditioning_v1.integration_v1.data_adapter import QualityFIVES
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.cross_section_preflight_v1_2026_12_02.geometry import ROOT,SectionCache,transform_coords
from research.cross_section_preflight_v1_2026_12_02.objective import pack_sections
class SectionFIVES(QualityFIVES):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.sections=SectionCache()
    def __getitem__(self,index):
        item=super().__getitem__(index)
        meta=self.sections.get(item["file"])
        item["sections"]=dict(meta,coords=transform_coords(meta["coords"],512,512,item["geometry"]))
        return item

def collate(samples):
    meta=[s["sections"] for s in samples]
    batch=default_collate([{k:v for k,v in s.items() if k!="sections"} for s in samples])
    batch["sections"]=pack_sections(meta,(len(samples),512,512))
    return batch

def loaders(cfg,attached,pin_memory=False):
    from research.cross_section_preflight_v1_2026_12_02.geometry import ROOT
    contract=load_frozen_contract(ROOT);folder=ROOT/"data/FIVES/train"
    images=sorted(str(p) for p in (folder/"Original").glob("*.png"))
    masks=sorted(str(p) for p in (folder/"Ground truth").glob("*.png"))
    klass=SectionFIVES if attached else QualityFIVES
    dataset=klass(cfg,images,masks,contract,mode="train")
    index={Path(p).name:i for i,p in enumerate(images)}
    loader=DataLoader(dataset,batch_size=cfg.batch_size,
      sampler=SubsetRandomSampler([index[n] for n in contract.fit_names],generator=torch.Generator().manual_seed(cfg.seed+1)),
      drop_last=True,num_workers=cfg.num_workers,pin_memory=pin_memory,persistent_workers=False,
      generator=torch.Generator().manual_seed(cfg.seed+2),collate_fn=collate if attached else None)
    return contract,loader

"""Raw nearest512 FIVES with an explicit post-/255 channel transform."""
from pathlib import Path
import torch
from research.quality_conditioning_v1.integration_v1.data_adapter import QualityFIVES,build_loaders
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from utils.split_manifest import manifest_indices
ROOT=Path(__file__).resolve().parents[2]
MEAN=(.485,.456,.406);STD=(.229,.224,.225)

def transform(image,arm):
    if arm=='raw':return image
    if arm!='imagenet':raise ValueError('Unknown normalization arm')
    mean=image.new_tensor(MEAN)[:,None,None];std=image.new_tensor(STD)[:,None,None]
    return (image-mean)/std

class NormalizationFIVES(QualityFIVES):
    def __getitem__(self,index):
        result=super().__getitem__(index)
        result['image']=transform(result['image'],self.CFG.study.arm)
        return result

def loaders(cfg):
    contract=load_frozen_contract(ROOT);folder=ROOT/'data/FIVES/train'
    images=sorted(str(p) for p in (folder/'Original').glob('*.png'))
    masks=sorted(str(p) for p in (folder/'Ground truth').glob('*.png'))
    manifest_indices(images,masks,cfg,verify_content=True)
    data=NormalizationFIVES(cfg,images,masks,contract)
    return contract,*build_loaders(cfg,data,pin_memory=True)

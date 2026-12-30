"""Fixed published DeepLabV3+ reference; offline weights only."""
import torch
from torch import nn
import segmentation_models_pytorch as smp
class DeepLabReference(nn.Module):
 def __init__(self):
  super().__init__()
  self.model=smp.DeepLabV3Plus(encoder_name='resnet34',encoder_depth=5,encoder_weights=None,
   encoder_output_stride=16,decoder_channels=256,decoder_atrous_rates=(12,24,36),
   in_channels=3,classes=1,activation=None,upsampling=4,aux_params=None)
  self.architecture='DeepLabV3Plus'
 def forward(self,image):return self.model(image)

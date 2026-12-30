"""Same quality adapter with the preplanned offline SMP U-Net++ base."""
import torch
from torch import nn
import segmentation_models_pytorch as smp
from research.quality_conditioning_v1.prototype_v1.model import QualityUNet


class QualityUnetPlusPlus(QualityUNet):
    def __init__(self, arm, *, encoder_weights=None, rho=0.1):
        nn.Module.__init__(self)
        if arm not in ('A2', 'QP') or encoder_weights is not None or rho != 0.1:
            raise ValueError('Only fixed offline A2/QP U-Net++ arms are supported')
        self.arm, self.rho = arm, float(rho)
        self.model = smp.UnetPlusPlus(encoder_name='resnet34', encoder_depth=5,
            encoder_weights=None, decoder_use_batchnorm=True,
            decoder_channels=(256,128,64,32,16), decoder_attention_type=None,
            in_channels=3, classes=1, activation=None, aux_params=None)
        channels = tuple(self.model.encoder.out_channels)
        if channels[-3:] != (128,256,512):
            raise ValueError('Unexpected encoder features')
        self.modulation_channels = channels[-3:]
        self.register_buffer('quality_priors', torch.empty(0))
        self.quality_head = None
        self.gamma_maps, self.beta_maps = nn.ModuleList(), nn.ModuleList()
        if arm == 'QP':
            with torch.random.fork_rng(devices=[]):
                self.quality_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                    nn.Linear(512,32), nn.ReLU(), nn.Linear(32,3))
                self.gamma_maps = nn.ModuleList(nn.Linear(3,c,bias=False) for c in channels[-3:])
                self.beta_maps = nn.ModuleList(nn.Linear(3,c,bias=False) for c in channels[-3:])
                for layer in list(self.gamma_maps) + list(self.beta_maps):
                    nn.init.zeros_(layer.weight)
        self.architecture = 'UnetPlusPlus'
        # forward/forward_with_quality/parameter count are the frozen adapter code.

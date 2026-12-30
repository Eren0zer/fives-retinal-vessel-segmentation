"""Isolated, offline-capable model prototype. No training or download entry point."""
from typing import NamedTuple, Optional
import torch
from torch import nn
import segmentation_models_pytorch as smp

ARMS = ('A2', 'QH', 'QC', 'QP')

class ModelOutput(NamedTuple):
    segmentation_logits: torch.Tensor
    quality_logits: Optional[torch.Tensor]

class QualityUNet(nn.Module):
    def __init__(self, arm, *, encoder_weights=None, quality_priors=None, rho=0.1):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown arm')
        # This prototype intentionally never downloads pretrained weights.
        # A future training factory must load and hash a verified local cache.
        if encoder_weights is not None:
            raise ValueError('Prototype only supports offline encoder_weights=None')
        if not 0 < rho <= 0.1:
            raise ValueError('Expected bounded residual rho in (0,0.1]')
        self.arm, self.rho = arm, float(rho)
        self.model = smp.Unet(encoder_name='resnet34', encoder_weights=None,
                              in_channels=3, classes=1, activation=None)
        channels = tuple(self.model.encoder.out_channels)
        if channels[-3:] != (128, 256, 512):
            raise ValueError('Unexpected encoder stages; refusing implicit adaptation')
        self.modulation_channels = channels[-3:]
        self.quality_head = None
        self.gamma_maps = nn.ModuleList()
        self.beta_maps = nn.ModuleList()
        if arm == 'QC':
            if quality_priors is None:
                raise ValueError('QC requires fit-only priors')
            priors = torch.as_tensor(quality_priors, dtype=torch.float32)
            if priors.shape != (3,) or not torch.isfinite(priors).all() or not ((priors >= 0) & (priors <= 1)).all():
                raise ValueError('Invalid quality priors')
            self.register_buffer('quality_priors', priors.clone())
        else:
            self.register_buffer('quality_priors', torch.empty(0))
        if arm != 'A2':
            # Additional modules must not alter the base-model or data RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.quality_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                    nn.Linear(512, 32), nn.ReLU(), nn.Linear(32, 3))
                if arm in ('QC', 'QP'):
                    self.gamma_maps = nn.ModuleList(nn.Linear(3, c, bias=False) for c in self.modulation_channels)
                    self.beta_maps = nn.ModuleList(nn.Linear(3, c, bias=False) for c in self.modulation_channels)
                    for layer in list(self.gamma_maps) + list(self.beta_maps):
                        nn.init.zeros_(layer.weight)

    def forward_with_quality(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('Expected BCHW RGB input')
        features = self.model.encoder(image)
        quality_logits = None if self.quality_head is None else self.quality_head(features[-1])
        if self.arm in ('QC', 'QP'):
            if self.arm == 'QC':
                condition = self.quality_priors.unsqueeze(0).expand(image.shape[0], -1)
            else:
                condition = quality_logits.detach().sigmoid()
            features = list(features)
            for offset, (gamma, beta) in enumerate(zip(self.gamma_maps, self.beta_maps)):
                index = len(features) - 3 + offset
                scale = 1 + self.rho * gamma(condition).tanh()
                shift = self.rho * beta(condition).tanh()
                features[index] = features[index] * scale[:, :, None, None] + shift[:, :, None, None]
        decoded = self.model.decoder(*features)
        logits = self.model.segmentation_head(decoded)
        return ModelOutput(logits, quality_logits)

    def forward(self, image):
        # Compatible tensor output; never interpreted as W-Net's auxiliary mask.
        return self.forward_with_quality(image).segmentation_logits

    def added_parameter_count(self):
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith('model.'))

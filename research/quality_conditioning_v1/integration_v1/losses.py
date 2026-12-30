"""Original CE_DiceLoss plus the explicitly separate fit-weighted quality task."""
from typing import NamedTuple
import torch
from torch import nn
from .contract import ROOT
from utils.losses import DiceLoss


class LossParts(NamedTuple):
    total: torch.Tensor
    segmentation: torch.Tensor
    quality: torch.Tensor


class QualityObjective(nn.Module):
    def __init__(self, positive_weights, coefficient=0.1):
        super().__init__()
        self.dice = DiceLoss()
        weights = torch.as_tensor(positive_weights, dtype=torch.float32)
        if weights.shape != (3,) or not torch.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError('Expected three positive fit-only BCE weights')
        self.segmentation_bce = nn.BCEWithLogitsLoss()
        self.quality_bce = nn.BCEWithLogitsLoss(pos_weight=weights)
        if coefficient != 0.1:
            raise ValueError('Expected fixed coefficient 0.1')
        self.coefficient = coefficient

    def forward(self, output, mask, quality_target):
        segmentation = 0.5 * self.dice(output.segmentation_logits, mask)
        segmentation = segmentation + 0.5 * self.segmentation_bce(output.segmentation_logits, mask)
        quality = segmentation.new_zeros(())
        if output.quality_logits is not None:
            if quality_target.shape != output.quality_logits.shape:
                raise ValueError('Quality target shape differs from logits')
            if not ((quality_target == 0) | (quality_target == 1)).all():
                raise ValueError('Quality targets must be binary defect indicators')
            quality = self.quality_bce(output.quality_logits, quality_target)
        return LossParts(segmentation + self.coefficient * quality, segmentation, quality)

"""Existing FIVES image/geometry implementation with partition-qualified labels."""
import copy
from pathlib import Path
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from .contract import ROOT
from datasets.fives import FIVES
from utils.split_manifest import manifest_indices


class QualityFIVES(FIVES):
    def __init__(self, cfg, images, masks, contract, mode='train'):
        if mode not in ('train', 'val'):
            raise ValueError('Expected fit or validation dataset mode')
        if cfg.get('clahe') or cfg.get('quality_aug'):
            raise ValueError('Quality adapter requires raw RGB and baseline geometry')
        super().__init__(cfg, images, masks, mode=mode)
        self.quality_contract = contract

    def __getitem__(self, index):
        name = Path(self.images_path[index]).name
        partition = 'fit' if self.mode == 'train' else 'val'
        target = self.quality_contract.target(name, partition)
        # Probe a private generator to record the exact draws consumed by FIVES.
        before = torch.get_rng_state()
        generator = torch.Generator().set_state(before)
        horizontal, vertical, rotation = 0, 0, 0
        if self.mode == 'train':
            horizontal = int(torch.rand((), generator=generator).item() < 0.5)
            vertical = int(torch.rand((), generator=generator).item() < 0.5)
            rotation = int(torch.randint(0, 4, (), generator=generator).item())
        image, mask = super().__getitem__(index)
        if not torch.equal(torch.get_rng_state(), generator.get_state()):
            raise ValueError('Underlying dataset geometry RNG contract changed')
        return {
            'image': image, 'mask': mask,
            'quality': torch.tensor(target, dtype=torch.float32),
            'file': name, 'geometry': horizontal + 2 * vertical + 4 * rotation,
        }


def build_loaders(cfg, dataset, *, pin_memory):
    contract = dataset.quality_contract
    names = [Path(path).name for path in dataset.images_path]
    if len(names) != len(set(names)) or set(names) != set(contract.fit_names) | set(contract.val_names):
        raise ValueError('Dataset membership differs from quality contract')
    index = {name: number for number, name in enumerate(names)}
    fit_indices = [index[name] for name in contract.fit_names]
    val_indices = [index[name] for name in contract.val_names]
    validation = copy.copy(dataset)
    validation.mode = 'val'
    fit_sampler = SubsetRandomSampler(fit_indices, generator=torch.Generator().manual_seed(cfg.seed + 1))
    val_sampler = SubsetRandomSampler(val_indices, generator=torch.Generator().manual_seed(56))
    fit_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, sampler=fit_sampler, drop_last=True,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(cfg.seed + 2), persistent_workers=False,
    )
    val_loader = DataLoader(
        validation, batch_size=cfg.batch_size, sampler=val_sampler, drop_last=True,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(57), persistent_workers=False,
    )
    if len(contract.fit_names) % cfg.batch_size or len(contract.val_names) % cfg.batch_size:
        raise ValueError('Batch policy would discard partition members')
    return fit_loader, val_loader


def frozen_loaders(cfg):
    from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
    contract = load_frozen_contract(ROOT)
    directory = (ROOT / 'data/FIVES/train').resolve()
    if Path(cfg['dataset']['path']).resolve() != directory.parent:
        raise ValueError('Dataset path differs from frozen raw FIVES root')
    images = sorted(str(path) for path in (directory / 'Original').glob('*.png'))
    masks = sorted(str(path) for path in (directory / 'Ground truth').glob('*.png'))
    manifest_indices(images, masks, cfg, verify_content=True)
    dataset = QualityFIVES(cfg, images, masks, contract)
    fit_loader, val_loader = build_loaders(cfg, dataset, pin_memory=True)
    return contract, fit_loader, val_loader

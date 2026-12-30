"""Prepare a technical GPU pilot or execute one with an explicit command flag."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from munch import Munch
from .contract import (ROOT, file_sha, pilot_configuration, verify_sources,
                       verify_contract, verify_initialization)
from .data_adapter import frozen_loaders
from .trainer_adapter import QualityTrainer
from research.quality_conditioning_v1.prototype_v1.model import QualityUNet
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from utils.training_state import atomic_json


def initialized_model(cfg):
    quality = cfg['quality']
    verify_initialization(quality['initialization'])
    model = QualityUNet(quality['arm'], quality_priors=quality['priors'] if quality['arm']=='QC' else None)
    state = torch.load(quality['initialization']['path'], map_location='cpu', weights_only=True)
    model.model.encoder.load_state_dict(state, strict=True)
    model.initialization_sha256 = quality['initialization']['sha256']
    return model


def execute_pilot(cfg):
    verify_sources(cfg)
    contract = load_frozen_contract(ROOT)
    verify_contract(cfg, contract)
    quality = cfg['quality']
    if quality['execution_kind'] != 'pilot' or quality['training_gate'] != 'preparation_only':
        raise ValueError('Expected a prepared technical pilot configuration')
    expected = (cfg['size'], cfg['batch_size'], cfg['num_workers'], cfg['epochs'], cfg['random_seed'])
    if expected != (512, 4, 2, 2, 55) or not cfg['amp']:
        raise ValueError('Pilot must use 512/batch4/workers2/AMP for two epochs')
    if cfg['lr_scheduler'] != {'args': {'T_max': 70}, 'type': 'CosineAnnealingLR'}:
        raise ValueError('Pilot scheduler must preserve T_max70')
    destination = Path(cfg['save_dir']).resolve()
    allowed = ROOT / 'runs/Q_quality_conditioning_v1/pilot'
    if not destination.is_relative_to(allowed) or destination == allowed or destination.exists():
        raise ValueError('Pilot destination is existing or outside the dedicated root')
    verify_initialization(quality['initialization'])
    if not torch.cuda.is_available():
        raise RuntimeError('Technical GPU pilot requires CUDA')
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    model = initialized_model(cfg)
    contract, fit_loader, val_loader = frozen_loaders(cfg)
    cfg['quality']['training_gate'] = 'explicit_training_authorization'
    trainer = QualityTrainer(model, cfg, contract, fit_loader, val_loader, 'cuda')
    result = trainer.train()
    result['resources'] = trainer.resources.summary()
    result['pilot_only'] = True
    result['completed_70_epoch_training'] = False
    atomic_json(destination / 'pilot_summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', choices=['A2', 'QH', 'QC', 'QP'])
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--destination')
    parser.add_argument('--output')
    parser.add_argument('--config')
    parser.add_argument('--execute-pilot', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        if args.execute_pilot or args.config or not args.destination or not args.output:
            parser.error('Preparation requires destination/output and no execution flag')
        output = Path(args.output).resolve()
        allowed = ROOT / 'research/quality_conditioning_v1'
        if not output.is_relative_to(allowed) or output.exists():
            parser.error('Prepared configuration must be a new research file')
        cfg = pilot_configuration(args.prepare, args.seed, args.destination)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(cfg, stream, indent=2, ensure_ascii=False)
        print(json.dumps({'prepared': str(output), 'training_started': False}))
        return
    if not args.execute_pilot or not args.config:
        parser.error('Execution requires an explicit --execute-pilot and prepared --config')
    with Path(args.config).open(encoding='utf-8') as stream:
        cfg = Munch.fromDict(json.load(stream))
    print(json.dumps(execute_pilot(cfg)))


if __name__ == '__main__':
    main()

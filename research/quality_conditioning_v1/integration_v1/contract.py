"""Source identity and fit-only configuration for the quality adapter."""
from pathlib import Path
import hashlib
import math
import sys

ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / 'benchmark'
if str(BENCHMARK) not in sys.path:
    sys.path.insert(0, str(BENCHMARK))

from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from utils.training_state import current_sources


def source_manifest():
    paths = []
    for name in ('prototype_v1', 'integration_v1'):
        paths.extend((ROOT / 'research/quality_conditioning_v1' / name).glob('*.py'))
    return {path.relative_to(ROOT).as_posix(): file_sha(path) for path in sorted(paths)}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4194304), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_sources(cfg):
    if cfg['quality']['source_sha256'] != source_manifest():
        raise ValueError('Quality adapter source identity changed')
    if cfg['quality']['base_source_sha256'] != current_sources(ROOT):
        raise ValueError('Benchmark source identity changed')


def verify_contract(cfg, contract):
    quality = cfg['quality']
    if quality['version'] != 'quality_adapter_v1':
        raise ValueError('Unknown quality adapter version')
    if quality['arm'] not in ('A2', 'QH', 'QC', 'QP'):
        raise ValueError('Unknown quality arm')
    if quality['priors'] != list(contract.priors):
        raise ValueError('Quality priors differ from fit membership')
    if quality['positive_weights'] != list(contract.positive_weights):
        raise ValueError('Quality BCE weights differ from fit membership')
    coefficient = quality['loss_weight']
    if isinstance(coefficient, bool) or not math.isfinite(coefficient) or coefficient != 0.1:
        raise ValueError('Expected fixed quality loss coefficient 0.1')
    if quality.get('rho') != 0.1:
        raise ValueError('Expected fixed residual coefficient 0.1')
    if cfg.get('clahe') or cfg.get('tta') or cfg.get('quality_aug') or cfg.get('quality_weight'):
        raise ValueError('Expected raw RGB and baseline sampling/geometry')


def local_encoder_receipt():
    path = Path.home() / '.cache/torch/hub/checkpoints/resnet34-333f7ec4.pth'
    digest = file_sha(path)
    if not digest.startswith('333f7ec4'):
        raise ValueError('Local ResNet34 cache differs from official filename digest')
    return {'path': str(path.resolve()), 'sha256': digest, 'kind': 'imagenet_resnet34'}


def verify_initialization(receipt):
    if receipt.get('kind') != 'imagenet_resnet34':
        raise ValueError('Expected local ImageNet ResNet34 initialization')
    path = Path(receipt['path']).resolve()
    if path.name != 'resnet34-333f7ec4.pth' or file_sha(path) != receipt['sha256']:
        raise ValueError('Local pretrained checkpoint changed')
    if not receipt['sha256'].startswith('333f7ec4'):
        raise ValueError('Unexpected pretrained checkpoint digest')


def pilot_configuration(arm, seed, destination):
    from ruamel.yaml import YAML
    if arm not in ('A2', 'QH', 'QC', 'QP') or seed not in (23, 42, 7):
        raise ValueError('Unknown arm or model seed')
    contract = load_frozen_contract(ROOT)
    with (ROOT / 'runs/A_raw/seed42/config.yaml').open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    path = Path(destination).resolve()
    allowed = ROOT / 'runs/Q_quality_conditioning_v1/pilot'
    if not path.is_relative_to(allowed) or path == allowed or path.exists():
        raise ValueError('Pilot requires a new directory below its dedicated root')
    cfg.update(seed=seed, save_dir=str(path), epochs=2, model={'type': 'QualityUNet', 'args': {}},
               clahe=False, tta=False)
    cfg.pop('quality_weight', None)
    cfg.pop('quality_aug', None)
    cfg['quality'] = {
        'version': 'quality_adapter_v1', 'arm': arm, 'execution_kind': 'pilot',
        'training_gate': 'preparation_only', 'loss_weight': 0.1, 'rho': 0.1,
        'priors': list(contract.priors), 'positive_weights': list(contract.positive_weights),
        'source_sha256': source_manifest(), 'base_source_sha256': current_sources(ROOT),
        'initialization': local_encoder_receipt(),
        'budget_note': '2 technical pilot epochs, 240 planned attempts, Cosine T_max70',
    }
    return cfg


def verify_execution(cfg, model, device):
    quality = cfg['quality']
    path = Path(cfg['save_dir']).resolve()
    if quality['execution_kind'] == 'synthetic':
        relative = path.relative_to(ROOT / 'runs')
        if not relative.parts[0].startswith('_quality_adapter_check_'):
            raise ValueError('Synthetic fixtures require an isolated temporary run root')
        if str(device) != 'cpu' or cfg.amp or cfg.epochs > 3 or cfg.size > 64:
            raise ValueError('Synthetic check exceeds its CPU fixture scope')
        if cfg['dataset']['type'] != 'QUALITY_SYNTHETIC':
            raise ValueError('Synthetic adapter checks require fixture data')
        return
    if quality['execution_kind'] != 'pilot' or quality['training_gate'] != 'explicit_training_authorization':
        raise ValueError('Explicit pilot authorization required')
    allowed = ROOT / 'runs/Q_quality_conditioning_v1/pilot'
    if not path.is_relative_to(allowed) or path == allowed:
        raise ValueError('Pilot destination outside dedicated root')
    if str(device) != 'cuda' or (cfg.size, cfg.batch_size, cfg.num_workers, cfg.epochs) != (512,4,2,2):
        raise ValueError('Pilot execution budget differs')
    if not cfg.amp or cfg.seed not in (23,42,7) or cfg.random_seed != 55:
        raise ValueError('Pilot seed or AMP setting differs')
    if cfg['optimizer'] != {'type':'Adam','args':{'lr':0.0001,'weight_decay':0.00001}}:
        raise ValueError('Pilot optimizer differs')
    if cfg['lr_scheduler'] != {'type':'CosineAnnealingLR','args':{'T_max':70}}:
        raise ValueError('Pilot scheduler differs')
    if cfg['loss'] != {'type':'CE_DiceLoss','args':{}} or cfg.val_per_epochs != 1:
        raise ValueError('Pilot loss or validation schedule differs')
    verify_initialization(quality['initialization'])
    if getattr(model, 'initialization_sha256', None) != quality['initialization']['sha256']:
        raise ValueError('Model does not carry the verified initialization receipt')

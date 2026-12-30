"""Strict full-run configurations and immutable protocol/source bindings."""
from pathlib import Path
import copy
import json

from research.final_eval_v1.common import read, sha, fresh, require, verify_plan
from research.quality_conditioning_v1.integration_v1.contract import (
    ROOT, pilot_configuration, verify_sources, verify_initialization)
from utils.training_state import canonical_config

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / 'protocol_v1'
RUNS = ROOT / 'runs/Q_quality_conditioning_v1/full_v1'
ARMS = ('A2', 'QH', 'QC', 'QP')
SEEDS = (23, 42, 7)


def execution_sources():
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(HERE.glob('*.py'))}


def verify_protocol():
    freeze = read(PROTOCOL / 'FREEZE.json')
    fresh(freeze['files'])
    fresh(freeze['original_source_files'])
    require(sha(PROTOCOL / 'PROTOCOL.json') ==
            read(PROTOCOL / 'READINESS.json')['protocol_sha256'], 'Protocol binding changed')
    verify_plan()
    return read(PROTOCOL / 'PROTOCOL.json')


def full_configuration(arm, seed):
    require(arm in ARMS and type(seed) is int and seed in SEEDS, 'Unknown arm/seed')
    verify_protocol()
    # The existing preparation factory reads frozen baseline metadata only.
    template = ROOT / 'runs/Q_quality_conditioning_v1/pilot/full_template' / arm / f'seed{seed}'
    cfg = pilot_configuration(arm, seed, template)
    cfg.update(save_dir=str((RUNS / arm / f'seed{seed}').resolve()), epochs=70)
    cfg['quality'].update(execution_kind='full', training_gate='preparation_only',
        worker_entry='full_minimal_windows_spawn_v1', execution_sources=execution_sources(),
        phase2_protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json'),
        phase2_freeze_sha256=sha(PROTOCOL / 'FREEZE.json'),
        budget_note='70 epochs,120 planned optimizer attempts per epoch,8400 total')
    return cfg


def verify_configuration(cfg, *, authorized=False):
    quality = cfg['quality']
    expected = full_configuration(quality['arm'], cfg['seed'])
    if authorized:
        expected['quality']['training_gate'] = 'explicit_training_authorization'
    require(canonical_config(cfg) == canonical_config(expected),
            'Full configuration differs from the fixed arm/seed/budget/source contract')
    verify_sources(cfg)
    verify_initialization(quality['initialization'])
    path = Path(cfg['save_dir']).resolve()
    require(path == (RUNS / quality['arm'] / f"seed{cfg['seed']}").resolve(),
            'Full destination differs from dedicated run path')


def verify_runtime_sources(cfg):
    require(cfg['quality']['execution_sources'] == execution_sources(),
            'Full runtime/evaluator sources changed')
    require(cfg['quality']['phase2_protocol_sha256'] == sha(PROTOCOL / 'PROTOCOL.json')
            and cfg['quality']['phase2_freeze_sha256'] == sha(PROTOCOL / 'FREEZE.json'),
            'Phase2 protocol changed')
    verify_sources(cfg)


def prepare_matrix(destination):
    destination = Path(destination).resolve()
    require(destination == HERE / 'configs' and not destination.exists(),
            'Config preparation requires the new full_v1/configs directory')
    configs = [(arm, seed, full_configuration(arm, seed)) for seed in SEEDS for arm in ARMS]
    require(all(not Path(cfg['save_dir']).exists() for _, _, cfg in configs),
            'A planned full run already exists')
    destination.mkdir()
    records = []
    for arm, seed, cfg in configs:
        path = destination / f'{arm}_seed{seed}.json'
        with path.open('x', encoding='utf-8') as stream:
            json.dump(cfg, stream, indent=2, ensure_ascii=False)
        records.append(dict(arm=arm, seed=seed, config=str(path), sha256=sha(path),
                            run=cfg['save_dir']))
    with (destination / 'MATRIX.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(records=records, execution_sources=execution_sources(),
                       training_started=False), stream, indent=2)
    return records


def load_prepared(path):
    path = Path(path).resolve()
    matrix = read(HERE / 'configs/MATRIX.json')
    matches = [row for row in matrix['records'] if Path(row['config']).resolve() == path]
    require(len(matches) == 1 and matches[0]['sha256'] == sha(path),
            'Configuration is absent from the prepared matrix or was changed')
    require(matrix['execution_sources'] == execution_sources(), 'Prepared sources changed')
    cfg = copy.deepcopy(read(path))
    verify_configuration(cfg)
    return cfg

"""Verify complete committed runs and paired sample/geometry traces read-only."""
from pathlib import Path
import math
import torch
from ruamel.yaml import YAML
from research.final_eval_v1.common import read, sha, rows, require
from utils.training_state import (read_identity, reference_path, check_history,
    canonical_config, history_bytes, SELECTION)
from utils.optimizer_counters import validate_state
from .contract import ROOT, verify_configuration, verify_runtime_sources, ARMS, SEEDS


def inspect_state(state, cfg, *, planned, draws):
    epochs = cfg['epochs']
    require(state['schema_version'] == 2 and state['checkpoint_role'] == 'epoch_boundary'
            and state['epoch'] == epochs and state['selection'] == SELECTION,
            'Run does not have its complete committed epoch budget')
    require(state['config'] == canonical_config(cfg), 'Checkpoint config differs')
    require(state['arch'] == cfg['model']['type'] and bool(state['state_dict']),
            'Wrong checkpoint model/state')
    check_history(state, cfg)
    require(bool(state['optimizer']) and bool(state['lr_scheduler']) and
            (state['amp_scaler'] is not None if cfg['amp'] else state['amp_scaler'] is None),
            'Optimizer/scheduler/scaler state missing')
    counters = validate_state(state['optimizer_step_counters'], epoch=epochs,
                             amp=bool(cfg['amp']), planned=planned)
    for row in state['metrics_history']:
        require(row['draws'] == draws and
                all(isinstance(row[key], str) and len(row[key]) == 64 and
                    all(c in '0123456789abcdef' for c in row[key])
                    for key in ('draw_order_sha256', 'geometry_sha256')),
                'Sampling/geometry trace is incomplete')
    return counters


def completed_run(path, *, require_summary=True):
    run = Path(path).resolve()
    with (run / 'config.yaml').open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    verify_configuration(cfg, authorized=True)
    require(Path(cfg['save_dir']).resolve() == run, 'Run path/config mismatch')
    identity, identity_hash = read_identity(cfg, ROOT)
    cp = run / cfg['dataset']['type'] / cfg['loss']['type']
    pointer = read(cp / 'resume.json')
    require(pointer['schema_version'] == 2 and pointer['run_identity_sha256'] == identity_hash
            and pointer['last']['epoch'] == cfg['epochs'], 'Final commit/identity missing')
    source_files = {str(run / name): sha(run / name)
                    for name in ('config.yaml', 'run_identity.json')}
    source_files[str(cp / 'resume.json')] = sha(cp / 'resume.json')
    loaded = {}
    for role, alias in (('last', f"checkpoint-epoch{cfg['epochs']}.pth"), ('best', 'checkpoint-best.pth')):
        reference = pointer[role]
        payload = reference_path(cp, reference)
        require(sha(payload) == reference['sha256'] == sha(cp / alias),
                'Committed checkpoint or exported alias changed')
        state = torch.load(payload, map_location='cpu', weights_only=False, mmap=True)
        require(state['epoch'] == reference['epoch'] and
                state['run_identity_sha256'] == identity_hash and
                state['config'] == canonical_config(cfg), 'Checkpoint identity/epoch differs')
        source_files[str(payload)] = reference['sha256']
        source_files[str(cp / alias)] = reference['sha256']
        loaded[role] = state
    last, best = loaded['last'], loaded['best']
    check_history(best, cfg)
    counters = inspect_state(last, cfg, planned=120, draws=480)
    require(best['epoch'] == last['best_epoch'] and best['best_f1'] == last['best_f1']
            and best['arch'] == cfg['model']['type'] and best['selection'] == SELECTION,
            'Best checkpoint does not match strict validation selection')
    for filename, expected in (('val_metrics.csv', last['metrics_history']),
                               ('optimizer_steps.csv', counters['history'])):
        file = run / filename
        require(file.is_file() and file.read_bytes() == history_bytes(expected),
                'CSV is incomplete or differs from committed history')
        source_files[str(file)] = sha(file)
    if require_summary:
        summary_path = run / 'training_summary.json'
        summary = read(summary_path)
        require(summary['status'] == 'NORMAL_COMPLETION' and summary['normal_exit'] == 0
                and summary['last_epoch'] == cfg['epochs'] and summary['optimizer_step_totals'] == counters['totals']
                and summary['best_epoch'] == last['best_epoch'] and
                summary['best_validation_F1'] == last['best_f1']
                and summary['checkpoint_hashes'] == {k: pointer[k]['sha256'] for k in ('last', 'best')}
                and math.isfinite(summary['elapsed_seconds']) and summary['elapsed_seconds'] > 0,
                'Normal completion summary missing/inconsistent')
        source_files[str(summary_path)] = sha(summary_path)
    verify_runtime_sources(cfg)
    return dict(arm=cfg['quality']['arm'], seed=cfg['seed'], run=str(run), config=cfg,
        config_sha256=sha(run / 'config.yaml'), best_checkpoint=str(cp / 'checkpoint-best.pth'),
        best_sha256=pointer['best']['sha256'], final_sha256=pointer['last']['sha256'],
        best_epoch=last['best_epoch'], best_validation_F1=last['best_f1'],
        optimizer_totals=counters['totals'], traces=[{key: row[key] for key in
             ('epoch', 'draw_order_sha256', 'geometry_sha256', 'draws')}
             for row in last['metrics_history']], source_files=source_files)


def verify_pairing(records):
    expected = {(arm, seed) for arm in ARMS for seed in SEEDS}
    require(len(records) == 12 and {(r['arm'], r['seed']) for r in records} == expected,
            'Registry requires all four arms and exact three seeds')
    for record in records:
        require([row['epoch'] for row in record['traces']] == list(range(1, 71))
                and all(row['draws'] == 480 for row in record['traces']),
                'Registry trace must cover70 complete epochs')
    for seed in SEEDS:
        matching = [row for row in records if row['seed'] == seed]
        require(all(row['traces'] == matching[0]['traces'] for row in matching),
                'Arm sampling/geometry differs within a seed')

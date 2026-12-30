"""Same committed-state/alias/CSV audit with the isolated architecture contract."""
from pathlib import Path
import math
import torch
from ruamel.yaml import YAML
from research.final_eval_v1.common import read, sha, require
from utils.training_state import (read_identity, reference_path, check_history,
    canonical_config, history_bytes, SELECTION)
from research.quality_conditioning_v1.full_v1.lineage import inspect_state
from .contract import ROOT, verify_configuration, verify_runtime_sources, ARMS, SEEDS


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
    require(len(records)==6 and {(r['arm'],r['seed']) for r in records} ==
            {(a,s) for a in ARMS for s in SEEDS}, 'Require all six architecture runs')
    for record in records:
        require([r['epoch'] for r in record['traces']]==list(range(1,71)) and
                all(r['draws']==480 for r in record['traces']), 'Incomplete 70-epoch traces')
    for seed in SEEDS:
        pair=[r for r in records if r['seed']==seed]
        require(pair[0]['traces']==pair[1]['traces'], 'Paired data/geometry differs')

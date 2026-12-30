"""Fail-closed creation of new runs; no historical run migration."""
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from research.normalization_selection_v1.state import SCHEMA, SELECTION, canonical_config, object_hash, current_sources

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = ROOT / 'runs/A_raw/seed23'


def require_seed(cfg):
    seed = cfg.get('seed')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('An explicit integer seed in [0, 2**32) is required')
    return seed


def checked_run_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / 'runs/norm_v1').resolve()) or path == (ROOT / 'runs/norm_v1').resolve():
        raise ValueError('Normalization study destination outside isolated run root')
    protected = PROTECTED.resolve()
    if (path.is_relative_to(protected) or protected.is_relative_to(path)
            or path.is_relative_to((ROOT / 'backups').resolve())
            or path == ROOT or not path.is_relative_to((ROOT / 'runs').resolve())):
        raise ValueError(f'Protected or invalid training destination: {path}')
    return path


def check_new_run_path(path):
    path = checked_run_path(path)
    if path.exists():
        raise FileExistsError(f'Run directory already exists; no config/log/checkpoint writes allowed: {path}')
    return path


def check_training_request(cfg, resume=None):
    require_seed(cfg)
    if cfg.get('resume'):
        raise ValueError('Legacy/implicit resume is forbidden; use explicit --resume with a new-run resume.json')
    if cfg['dataset']['type'] == 'FIVES':
        if not cfg.get('split_manifest') or not cfg.get('split_manifest_sha256'):
            raise ValueError('FIVES training requires a pinned frozen split manifest')
        if cfg.get('random_seed') != 55:
            raise ValueError('FIVES training must use the completed A split seed 55')
    if resume is None:
        return check_new_run_path(cfg['save_dir'])
    path = checked_run_path(cfg['save_dir'])
    from research.normalization_selection_v1.state import check_resume_request
    check_resume_request(cfg, resume, ROOT)
    return path


def claim_new_run(cfg):
    """Exclusively create a new run; even existing empty directories are rejected."""
    path = check_training_request(cfg)
    from ruamel.yaml import YAML
    config = canonical_config(cfg)
    identity = {
        'schema_version': SCHEMA, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'config': config,
        'config_sha256': object_hash(config),
        'split_manifest_sha256': cfg.get('split_manifest_sha256'),
        'checkpoint_selection': SELECTION,
        'python': platform.python_version(),
        'source_sha256': current_sources(ROOT),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    with (path / 'config.yaml').open('x', encoding='utf-8') as stream:
        YAML(typ='safe').dump(config, stream)
    with (path / 'run_identity.json').open('x', encoding='utf-8') as stream:
        json.dump(identity, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    return identity

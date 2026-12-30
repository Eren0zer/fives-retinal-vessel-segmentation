"""Transactional epoch-boundary resume for NEW runs only.

An immutable state file is written before resume.json is atomically published.
That pointer is the commit record. CSV/best/periodic exports are recoverable
views of committed state, not evidence that an epoch finished.
"""
import csv
import hashlib
import io
import importlib.metadata
import json
import math
import multiprocessing
import os
import platform
import random
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SubsetRandomSampler, WeightedRandomSampler

from utils.split_manifest import file_sha256
from utils.optimizer_counters import validate_state as validate_optimizer_counters

SCHEMA = 3
SELECTION = 'unrounded per-image validation macro Dice; strict greater-than; earliest tie'
STATE_NAME = re.compile(r'epoch-[0-9]+-[0-9a-f]{32}\.pth\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_config(cfg):
    result = json.loads(json.dumps(cfg))
    for key in ('save_dir', 'split_manifest', 'quality_csv'):
        if result.get(key):
            result[key] = str(Path(result[key]).resolve())
    if result.get('dataset', {}).get('path'):
        result['dataset']['path'] = str(Path(result['dataset']['path']).resolve())
    return result


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def current_sources(root):
    return {p.relative_to(root).as_posix(): file_sha256(p)
            for folder in ('benchmark', 'scripts')
            for p in sorted((root / folder).rglob('*.py'))}


def environment(device):
    device = torch.device(device)
    result = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'processor': platform.processor(), 'machine': platform.machine(),
        'torch': str(torch.__version__), 'numpy': np.__version__,
        'device_type': device.type, 'cuda_build': torch.version.cuda,
        'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'mkldnn': torch.backends.mkldnn.enabled,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'pythonhashseed_environment': os.environ.get('PYTHONHASHSEED'),
    }
    result['packages'] = {}
    for name in ('torchvision', 'segmentation-models-pytorch', 'timm', 'scikit-learn',
                 'opencv-python-headless', 'opencv-python', 'ruamel.yaml', 'tensorboard'):
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][name] = None
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        result.update(gpu=props.name, gpu_capability=[props.major, props.minor],
                      cuda_device_count=torch.cuda.device_count(), cudnn=torch.backends.cudnn.version(),
                      cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return result


class RunLock:
    """OS lock released automatically on process exit; never remove a stale PID lock."""
    def __init__(self, run_dir):
        self.stream = (Path(run_dir) / '.training.lock').open('a+b')
        try:
            self.stream.seek(0, 2)
            if self.stream.tell() == 0:
                self.stream.write(b'0')
                self.stream.flush()
            self.stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError):
            self.stream.close()
            raise RuntimeError('Run is locked by another training process') from None

    def close(self):
        if self.stream.closed:
            return
        try:
            self.stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()


def atomic_write(path, write):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    atomic_write(path, lambda stream: stream.write(data))


def journal_directory(checkpoint_dir, create=False):
    checkpoint_dir = Path(checkpoint_dir).resolve()
    directory = checkpoint_dir / 'resume_states'
    require(not directory.is_symlink() and directory.resolve() == directory,
            'Journal directory is redirected; refusing to write or clean up')
    if create:
        directory.mkdir(exist_ok=True)
    return directory


def reference_path(checkpoint_dir, reference):
    relative = Path(reference['file'])
    require(not relative.is_absolute() and len(relative.parts) == 2 and
            relative.parts[0] == 'resume_states' and STATE_NAME.fullmatch(relative.name),
            'Invalid resume state reference')
    directory = journal_directory(checkpoint_dir)
    raw_path = Path(checkpoint_dir) / relative
    require(not raw_path.is_symlink(), 'Resume state is a symlink')
    path = raw_path.resolve()
    require(path.parent == directory,
            'Resume state path escapes its directory')
    require(path.is_file() and not path.is_symlink(), f'Resume state missing or symlink: {path}')
    return path


def read_identity(cfg, root):
    run_dir = Path(cfg['save_dir']).resolve()
    path = run_dir / 'run_identity.json'
    require(path.is_file(), 'Legacy/incomplete run has no resumable run identity; no state is invented')
    identity = json.loads(path.read_text(encoding='utf-8'))
    require(identity.get('schema_version') == SCHEMA,
            'Legacy run identity cannot support exact resume; no migration is performed')
    effective = canonical_config(cfg)
    require(identity['config_sha256'] == object_hash(identity['config']) and identity['config'] == effective,
            'Resume config mismatch (architecture/loss/optimizer/scheduler/seeds/budget included)')
    require(identity['source_sha256'] == current_sources(root), 'Training source code changed; resume refused')
    from ruamel.yaml import YAML
    with (run_dir / 'config.yaml').open(encoding='utf-8') as stream:
        saved_config = YAML(typ='safe').load(stream)
    require(canonical_config(saved_config) == effective, 'Recorded config.yaml was changed')
    return identity, file_sha256(path)


def check_resume_request(cfg, pointer_path, root):
    """Read-only preflight; full payload/environment checked under the OS lock."""
    run_dir = Path(cfg['save_dir']).resolve()
    identity, identity_hash = read_identity(cfg, root)
    expected = run_dir / cfg['dataset']['type'] / cfg['loss']['type'] / 'resume.json'
    pointer_path = Path(pointer_path).resolve()
    require(pointer_path == expected.resolve() and pointer_path.is_relative_to(run_dir),
            'Resume requires this run\'s committed resume.json, not a legacy/best/periodic weight file')
    require(pointer_path.is_file(), 'No committed epoch is available for resume')
    pointer = json.loads(pointer_path.read_text(encoding='utf-8'))
    require(pointer.get('schema_version') == SCHEMA and pointer['run_identity_sha256'] == identity_hash,
            'Resume pointer/run identity mismatch')
    last = pointer['last']
    require(type(last['epoch']) is int and 1 <= last['epoch'] < cfg['epochs'],
            'Run already complete or committed epoch invalid; budget cannot be extended by resume')
    reference_path(pointer_path.parent, last)
    if pointer.get('best'):
        reference_path(pointer_path.parent, pointer['best'])
    return identity, pointer


def loader_state(loader):
    if loader is None:
        return None
    require(not loader.persistent_workers, 'Exact epoch resume requires persistent_workers=False')
    require(loader.worker_init_fn is None, 'Custom worker_init_fn is outside the supported resume contract')
    require(type(loader.sampler) in (SubsetRandomSampler, WeightedRandomSampler),
            'Unsupported sampler for exact resume')
    require(loader.generator is not None and loader.sampler.generator is not None,
            'Explicit loader and sampler generators are required for resume')
    sampler = loader.sampler
    signature = {
        'sampler': type(sampler).__name__, 'dataset_size': len(loader.dataset),
        'batch_size': loader.batch_size, 'drop_last': loader.drop_last,
        'num_workers': loader.num_workers, 'prefetch_factor': loader.prefetch_factor,
        'pin_memory': loader.pin_memory, 'persistent_workers': loader.persistent_workers,
        'dataset_mode': getattr(loader.dataset, 'mode', None),
        'worker_context': loader.multiprocessing_context.get_start_method()
                          if loader.multiprocessing_context else
                          (multiprocessing.get_context().get_start_method() if loader.num_workers else None),
    }
    if type(sampler) is SubsetRandomSampler:
        signature['indices'] = [int(i) for i in sampler.indices]
    else:
        signature.update(weights_sha256=hashlib.sha256(sampler.weights.cpu().numpy().tobytes()).hexdigest(),
                         num_samples=sampler.num_samples, replacement=sampler.replacement)
    return {'signature': signature, 'loader_generator': loader.generator.get_state(),
            'sampler_generator': sampler.generator.get_state()}


def capture_rng(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else None}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if torch.device(device).type == 'cuda':
        require(state['torch_cuda'] is not None and len(state['torch_cuda']) == torch.cuda.device_count(),
                'CUDA RNG device count mismatch')
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    else:
        require(state['torch_cuda'] is None, 'Cannot resume a CUDA run on CPU as an exact continuation')


def history_bytes(rows):
    if not rows:
        return None
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def check_history(state, cfg):
    rows = state['metrics_history']
    expected = list(range(cfg['val_per_epochs'], state['epoch'] + 1, cfg['val_per_epochs']))
    require([row['epoch'] for row in rows] == expected, 'Committed metric epoch sequence is invalid')
    if rows:
        require(all(math.isfinite(row['macro_dice']) for row in rows), 'Non-finite committed best metric')
        best = max(rows, key=lambda row: row['macro_dice'])
        require(state['best_epoch'] == best['epoch'] and state['best_score'] == best['macro_dice'],
                'Best checkpoint selection differs from strict per-image macro Dice selection')
    else:
        require(state['best_epoch'] is None and state['best_score'] == -1.0, 'Invalid initial best metric')


def check_metrics_export(path, rows):
    """Only a committed history or its prefix may be recovered automatically."""
    path = Path(path)
    if not path.exists():
        return
    require(bool(rows), 'Unexpected metrics export without committed validation history')
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        actual = list(reader)
        require(reader.fieldnames == list(rows[0]), 'Metrics export header was changed')
    expected = [{key: str(value) for key, value in row.items()} for row in rows]
    require(len(actual) <= len(expected) and actual == expected[:len(actual)],
            'Metrics export is not a prefix of committed history; refusing to overwrite records')


def export_alias(source, dest, allowed_hashes):
    dest = Path(dest)
    source_hash = file_sha256(source)
    if dest.exists():
        existing = file_sha256(dest)
        require(existing in allowed_hashes, f'Unrecognized checkpoint export; refusing overwrite: {dest}')
        if existing == source_hash:
            return
    temporary = dest.with_name('.' + dest.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        try:
            os.link(source, temporary)
        except OSError:
            with Path(source).open('rb') as incoming, temporary.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
                outgoing.flush()
                os.fsync(outgoing.fileno())
        require(file_sha256(temporary) == source_hash, 'Checkpoint export copy mismatch')
        os.replace(temporary, dest)
    finally:
        if temporary.exists():
            temporary.unlink()


def sync_exports(trainer, pointer):
    step_rows = trainer.optimizer_counters.history
    step_path = Path(trainer.CFG.save_dir) / 'optimizer_steps.csv'
    check_metrics_export(step_path, step_rows)
    step_bytes = history_bytes(step_rows)
    if step_bytes is not None and (not step_path.exists() or step_path.read_bytes() != step_bytes):
        atomic_write(step_path, lambda stream: stream.write(step_bytes))
    rows = trainer.metrics_history
    path = Path(trainer.CFG.save_dir) / 'val_metrics.csv'
    check_metrics_export(path, rows)
    data = history_bytes(rows)
    if data is not None and (not path.exists() or path.read_bytes() != data):
        atomic_write(path, lambda stream: stream.write(data))
    best = pointer.get('best')
    if best:
        allowed = {best['sha256']}
        if pointer.get('previous_best'):
            allowed.add(pointer['previous_best']['sha256'])
        export_alias(reference_path(trainer.checkpoint_dir, best),
                     Path(trainer.checkpoint_dir) / 'checkpoint-best.pth', allowed)
    last = pointer['last']
    if last['epoch'] % trainer.CFG.save_period == 0 or last['epoch'] == trainer.CFG.epochs:
        export_alias(reference_path(trainer.checkpoint_dir, last),
                     Path(trainer.checkpoint_dir) / f'checkpoint-epoch{last["epoch"]}.pth',
                     {last['sha256']})


def commit_epoch(trainer, epoch, improved):
    """Commit only after the epoch iterator, scheduler step and validation finish."""
    state = {
        'schema_version': SCHEMA, 'checkpoint_role': 'epoch_boundary',
        'arch': type(trainer.model).__name__, 'epoch': epoch,
        'state_dict': trainer.model.state_dict(), 'optimizer': trainer.optimizer.state_dict(),
        'lr_scheduler': trainer.lr_scheduler.state_dict(),
        'amp_scaler': trainer.scaler.state_dict() if trainer.CFG.amp else None,
        'config': canonical_config(trainer.CFG),
        'run_identity_sha256': trainer.run_identity_sha256,
        'best_score': trainer.best_score, 'best_epoch': trainer.best_epoch,
        'selection': SELECTION, 'metrics_history': trainer.metrics_history,
        'optimizer_step_counters': trainer.optimizer_counters.state_dict(),
        'environment': environment(trainer.device),
        'loaders': {'train': loader_state(trainer.train_loader), 'val': loader_state(trainer.val_loader)},
        'rng': capture_rng(trainer.device),
    }
    check_history(state, trainer.CFG)
    validate_optimizer_counters(state['optimizer_step_counters'], epoch=epoch,
                                amp=bool(trainer.CFG.amp), planned=len(trainer.train_loader))
    directory = journal_directory(trainer.checkpoint_dir, create=True)
    path = directory / f'epoch-{epoch}-{uuid.uuid4().hex}.pth'
    # The unique state filename is never overwritten.
    atomic_write(path, lambda stream: torch.save(state, stream))
    last = {'file': path.relative_to(Path(trainer.checkpoint_dir).resolve()).as_posix(),
            'sha256': file_sha256(path), 'epoch': epoch}
    old = trainer.resume_pointer or {}
    pointer = {'schema_version': SCHEMA, 'run_identity_sha256': trainer.run_identity_sha256,
               'last': last, 'previous': old.get('last'),
               'best': last if improved else old.get('best'),
               'previous_best': old.get('best')}
    # Single atomic commit point. A crash before it leaves the old pointer valid.
    atomic_json(Path(trainer.checkpoint_dir) / 'resume.json', pointer)
    trainer.resume_pointer = pointer
    trainer.last_epoch = epoch
    sync_exports(trainer, pointer)
    # Only this new-run journal's generated transient files are garbage-collected.
    # Periodic checkpoint aliases are retained; existing A directories are unreachable.
    keep = {reference['file'] for key in ('last', 'previous', 'best', 'previous_best')
            if (reference := pointer.get(key)) is not None}
    for candidate in directory.iterdir():
        if STATE_NAME.fullmatch(candidate.name) and candidate.relative_to(Path(trainer.checkpoint_dir).resolve()).as_posix() not in keep:
            require(candidate.resolve().parent == directory.resolve() and not candidate.is_symlink(),
                    'Refusing journal cleanup outside its generated directory')
            candidate.unlink()


def restore_training(trainer, pointer_path, root):
    identity, pointer = check_resume_request(trainer.CFG, pointer_path, root)
    last = pointer['last']
    path = reference_path(trainer.checkpoint_dir, last)
    require(file_sha256(path) == last['sha256'], 'Resume payload hash mismatch')
    if pointer.get('best'):
        best = reference_path(trainer.checkpoint_dir, pointer['best'])
        require(file_sha256(best) == pointer['best']['sha256'], 'Best payload hash mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    required = {'lr_scheduler', 'amp_scaler', 'rng', 'loaders', 'best_score', 'best_epoch', 'metrics_history',
                'environment', 'optimizer_step_counters'}
    require(required.issubset(state) and state.get('schema_version') == SCHEMA and
            state.get('checkpoint_role') == 'epoch_boundary', 'Legacy/incomplete checkpoint; exact resume unavailable')
    require(state['run_identity_sha256'] == trainer.run_identity_sha256 and state['epoch'] == last['epoch'],
            'Resume state identity/epoch mismatch')
    require(state['config'] == canonical_config(trainer.CFG) and state['selection'] == SELECTION and
            state['arch'] == type(trainer.model).__name__, 'Training protocol differs from saved state')
    require(state['environment'] == environment(trainer.device), 'Runtime environment changed; exact resume refused')
    require((pointer['best']['epoch'] if pointer.get('best') else None) == state['best_epoch'],
            'Best pointer differs from committed best epoch')
    check_history(state, trainer.CFG)
    checked_counters = validate_optimizer_counters(state['optimizer_step_counters'], epoch=state['epoch'],
                            amp=bool(trainer.CFG.amp), planned=len(trainer.train_loader))
    for name, loader in (('train', trainer.train_loader), ('val', trainer.val_loader)):
        current, saved = loader_state(loader), state['loaders'][name]
        require((current is None) == (saved is None), 'Loader availability changed')
        if current is not None:
            require(current['signature'] == saved['signature'], f'{name} loader/sampler changed')
    check_metrics_export(Path(trainer.CFG.save_dir) / 'val_metrics.csv', state['metrics_history'])
    check_metrics_export(Path(trainer.CFG.save_dir) / 'optimizer_steps.csv', checked_counters['history'])
    trainer.model.load_state_dict(state['state_dict'], strict=True)
    trainer.optimizer.load_state_dict(state['optimizer'])
    trainer.lr_scheduler.load_state_dict(state['lr_scheduler'])
    if trainer.CFG.amp:
        require(state['amp_scaler'] is not None, 'AMP scaler state missing')
        trainer.scaler.load_state_dict(state['amp_scaler'])
    else:
        require(state['amp_scaler'] is None, 'AMP setting changed')
    trainer.best_score, trainer.best_epoch = state['best_score'], state['best_epoch']
    trainer.metrics_history = state['metrics_history']
    trainer.optimizer_counters.load_state_dict(checked_counters, epoch=state['epoch'], planned=len(trainer.train_loader))
    trainer.resume_pointer = pointer
    trainer.start_epoch = last['epoch'] + 1
    trainer.last_epoch = last['epoch']
    sync_exports(trainer, pointer)
    # Restore only after object construction and export repair, before any iterator.
    for name, loader in (('train', trainer.train_loader), ('val', trainer.val_loader)):
        if loader is not None:
            loader.generator.set_state(state['loaders'][name]['loader_generator'])
            loader.sampler.generator.set_state(state['loaders'][name]['sampler_generator'])
    restore_rng(state['rng'], trainer.device)
    return identity

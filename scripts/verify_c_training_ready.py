"""Read-only C/seed23 preflight. No model/loader iteration or output creation."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmark'
sys.path.insert(0, str(BENCH))


def verify_completed_b():
    """Read-only comparison to the already observed B completion identities."""
    import csv
    from utils.split_manifest import file_sha256, require
    folder = ROOT / 'runs/B_lab_clahe/seed23'
    checkpoint = folder / 'FIVES/CE_DiceLoss'
    expected = {'best': 'a1bddfa70c3d67d3f6316389635eb0ff2a1ea2381a080279a2becf7dd63ff612',
                'last': 'dc0da46a390c91f518c0f61c2be33c9d605a2d98a92b3463d1168ce4fba6a5b5'}
    pointer = json.loads((checkpoint / 'resume.json').read_text(encoding='utf-8'))
    require(file_sha256(folder / 'run_identity.json') == pointer['run_identity_sha256'] ==
            'a8e7dede4f2f7b2093ea5c8a78890dcd8609f90748ec8f870921c2efaa7b0084', 'B run identity changed')
    for role, epoch, alias in (('best', 42, 'checkpoint-best.pth'), ('last', 70, 'checkpoint-epoch70.pth')):
        ref = pointer[role]
        relative = Path(ref['file'])
        require(not relative.is_absolute() and len(relative.parts) == 2 and relative.parts[0] == 'resume_states',
                'Invalid B state reference')
        require(ref['epoch'] == epoch and ref['sha256'] == expected[role] and
                file_sha256(checkpoint / alias) == expected[role] and
                file_sha256(checkpoint / relative) == expected[role], 'B checkpoint identity differs')
    summary = json.loads((folder / 'pilot_summary.json').read_text(encoding='utf-8'))
    require(summary['epochs'] == 70 and summary['optimizer_step_totals'] ==
            {'attempts': 8400, 'successful_updates': 8399, 'amp_skipped': 1}, 'B summary differs')
    with (folder / 'val_metrics.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([int(r['epoch']) for r in rows] == list(range(1, 71)), 'B validation history differs')
    best = max(rows, key=lambda r: float(r['F1']))
    require(int(best['epoch']) == 42 and float(best['F1']) == .9173 and float(rows[-1]['F1']) == .9170,
            'B validation best/final differs')
    with (folder / 'optimizer_steps.csv').open(newline='', encoding='utf-8') as stream:
        steps = list(csv.DictReader(stream))
    from utils.optimizer_counters import validate_state
    steps = [{k: int(v) for k, v in row.items()} for row in steps]
    validate_state({'schema_version': 1, 'amp': True, 'history': steps, 'totals': summary['optimizer_step_totals']},
                   epoch=70, amp=True, planned=120)
    print('COMPLETED B VERIFIED: best42/final70 hashes, identity, metrics and step totals consistent.', flush=True)


def main():
    import torch
    from munch import Munch
    from ruamel.yaml import YAML
    from datasets.fives import FIVES
    from datasets.utils import fives_loader
    from utils.split_manifest import file_sha256, require
    from utils.run_safety import check_training_request
    from utils.training_state import SELECTION
    import verify_protected_a

    os.chdir(BENCH)
    path = ROOT / 'configs/frozen/C_green_clahe.yaml'
    config_hash = file_sha256(path)
    with path.open(encoding='utf-8') as stream:
        cfg = Munch(YAML(typ='safe').load(stream))
    expected = {'seed': 23, 'seeds': [23, 42, 7], 'random_seed': 55, 'size': 512,
                'batch_size': 4, 'epochs': 70, 'num_workers': 2, 'amp': True,
                'clahe': False, 'tta': False, 'val_per_epochs': 1, 'threshold': .5}
    require(all(cfg.get(k) == v and type(cfg.get(k)) is type(v) for k, v in expected.items()),
            'C frozen config differs from the approved protocol')
    require(cfg.model == {'type': 'Unet', 'args': {}} and
            cfg.loss == {'type': 'CE_DiceLoss', 'args': {}} and
            cfg.optimizer == {'type': 'Adam', 'args': {'lr': 1e-4, 'weight_decay': 1e-5}} and
            cfg.lr_scheduler == {'type': 'CosineAnnealingLR', 'args': {'T_max': 70}},
            'Architecture/loss/optimizer/scheduler differs')
    require(not cfg.get('quality_aug') and not cfg.get('quality_weight') and not cfg.get('resume'),
            'C cannot enable E augmentation/sampling or implicit resume')
    require(cfg.dataset == {'type': 'FIVES', 'path': '../data/FIVES_green_clahe', 'args': {}} and
            cfg.preprocessing_id == 'green_clahe' and cfg.preprocessing_spec ==
            {'method': 'green_clahe', 'parameters': {'clip': 2.0, 'tile': 8}}, 'C offline recipe differs')
    require(Path(cfg.split_manifest).resolve() == ROOT / 'data/splits/A_raw_seed23_split55' and
            cfg.split_manifest_sha256 == 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444',
            'Expected the original pinned split55')
    require(Path(cfg.save_dir).resolve() == ROOT / 'runs/C_green_clahe/seed23', 'Unexpected C destination')
    check_training_request(cfg)
    require(hasattr(torch.optim.Optimizer, 'register_step_post_hook'), 'Optimizer post-hook unavailable')
    require(torch.cuda.is_available(), 'CUDA unavailable: do not start full C training on CPU')
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch={torch.__version__}', flush=True)
    folder = Path(cfg.dataset['path']) / 'train'
    require(file_sha256(folder / 'preprocessing.json') ==
            'f9dee2fd6ea35401bb5274d17846ce4e83785e45108edead4accfee17f33081a',
            'C preprocessing manifest differs from the previously verified package')
    images = sorted(str(p) for p in (folder / 'Original').glob('*.png'))
    masks = sorted(str(p) for p in (folder / 'Ground truth').glob('*.png'))
    require(len(images) == len(masks) == 600, 'Expected 600 prepared C pairs')
    print('Verifying split/order, duplicates, recipe/runtime and 1200 C file hashes...', flush=True)
    dataset = FIVES(cfg, images, masks, mode='train')
    train, val = fives_loader(dataset, cfg)  # No iteration: no workers/model/forward computation.
    require(len(train.sampler) == 480 and len(val.sampler) == 120 and len(train) == 120 and len(val) == 30,
            'C partition or planned batch budget differs')
    require(val.dataset.mode == 'val' and train.dataset.mode == 'train', 'Validation augmentation mode differs')
    require(cfg.dataset_provenance['manifest_sha256'] == file_sha256(folder / 'preprocessing.json'),
            'C data identity not bound')
    require(SELECTION == 'legacy rounded batch-pooled validation F1; strict greater-than',
            'Checkpoint selection differs')
    split = json.loads((Path(cfg.split_manifest) / 'split.json').read_text(encoding='utf-8'))
    saved_argv = sys.argv
    try:
        sys.argv = ['verify_protected_a.py', '--backup-report', split['backup_report']]
        verify_protected_a.main()  # Read-only hashes/mtimes and backup-copy verification.
    finally:
        sys.argv = saved_argv
    verify_completed_b()
    require(file_sha256(path) == config_hash, 'Frozen C config changed during preflight')
    check_training_request(cfg)  # Destination must still not exist, even as an empty directory.
    print('C/SEED23 PREFLIGHT: PASS', flush=True)
    print('Split55=480/120; model seed23; Green-channel CLAHE clip2/tile8 applied offline ONCE.', flush=True)
    print('U-Net / CE_DiceLoss / 512 / batch4 / 70 epochs; planned attempts=120/epoch, 8400 total.', flush=True)
    print('New destination: ' + str(Path(cfg.save_dir).resolve()), flush=True)
    print('Read-only only: no run created, no training, official-test evaluation or TTA.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

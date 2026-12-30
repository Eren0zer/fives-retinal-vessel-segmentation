"""Read-only B/seed23 preflight. No model/loader iteration or output creation."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmark'
sys.path.insert(0, str(BENCH))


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
    path = ROOT / 'configs/frozen/B_lab_clahe.yaml'
    config_hash = file_sha256(path)
    with path.open(encoding='utf-8') as stream:
        cfg = Munch(YAML(typ='safe').load(stream))
    expected = {'seed': 23, 'seeds': [23, 42, 7], 'random_seed': 55, 'size': 512,
                'batch_size': 4, 'epochs': 70, 'num_workers': 2, 'amp': True,
                'clahe': False, 'tta': False, 'val_per_epochs': 1, 'threshold': .5}
    require(all(cfg.get(k) == v and type(cfg.get(k)) is type(v) for k, v in expected.items()),
            'B frozen config differs from the approved protocol')
    require(cfg.model == {'type': 'Unet', 'args': {}} and
            cfg.loss == {'type': 'CE_DiceLoss', 'args': {}} and
            cfg.optimizer == {'type': 'Adam', 'args': {'lr': 1e-4, 'weight_decay': 1e-5}} and
            cfg.lr_scheduler == {'type': 'CosineAnnealingLR', 'args': {'T_max': 70}},
            'Architecture/loss/optimizer/scheduler differs')
    require(not cfg.get('quality_aug') and not cfg.get('quality_weight') and not cfg.get('resume'),
            'B cannot enable E augmentation/sampling or implicit resume')
    require(cfg.dataset == {'type': 'FIVES', 'path': '../data/FIVES_lab_clahe', 'args': {}} and
            cfg.preprocessing_id == 'lab_clahe' and cfg.preprocessing_spec ==
            {'method': 'lab_clahe', 'parameters': {'clip': 2.0, 'tile': 8}}, 'B offline recipe differs')
    require(Path(cfg.split_manifest).resolve() == ROOT / 'data/splits/A_raw_seed23_split55' and
            cfg.split_manifest_sha256 == 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444',
            'Expected the original pinned split55')
    require(Path(cfg.save_dir).resolve() == ROOT / 'runs/B_lab_clahe/seed23', 'Unexpected B destination')
    check_training_request(cfg)
    require(hasattr(torch.optim.Optimizer, 'register_step_post_hook'), 'Optimizer post-hook unavailable')
    require(torch.cuda.is_available(), 'CUDA unavailable: do not start full B training on CPU')
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch={torch.__version__}', flush=True)
    folder = Path(cfg.dataset['path']) / 'train'
    require(file_sha256(folder / 'preprocessing.json') ==
            'd065157a270dd46bd2cacdeae0c17769b18a4a32d9eaede22ff069bc70a2fdb5',
            'B preprocessing manifest differs from the previously verified package')
    images = sorted(str(p) for p in (folder / 'Original').glob('*.png'))
    masks = sorted(str(p) for p in (folder / 'Ground truth').glob('*.png'))
    require(len(images) == len(masks) == 600, 'Expected 600 prepared B pairs')
    print('Verifying split/order, duplicates, recipe/runtime and 1200 B file hashes...', flush=True)
    dataset = FIVES(cfg, images, masks, mode='train')
    train, val = fives_loader(dataset, cfg)  # No iteration: no workers/model/forward computation.
    require(len(train.sampler) == 480 and len(val.sampler) == 120 and len(train) == 120 and len(val) == 30,
            'B partition or planned batch budget differs')
    require(val.dataset.mode == 'val' and train.dataset.mode == 'train', 'Validation augmentation mode differs')
    require(cfg.dataset_provenance['manifest_sha256'] == file_sha256(folder / 'preprocessing.json'),
            'B data identity not bound')
    require(SELECTION == 'legacy rounded batch-pooled validation F1; strict greater-than',
            'Checkpoint selection differs')
    split = json.loads((Path(cfg.split_manifest) / 'split.json').read_text(encoding='utf-8'))
    saved_argv = sys.argv
    try:
        sys.argv = ['verify_protected_a.py', '--backup-report', split['backup_report']]
        verify_protected_a.main()  # Read-only hashes/mtimes and backup-copy verification.
    finally:
        sys.argv = saved_argv
    require(file_sha256(path) == config_hash, 'Frozen B config changed during preflight')
    check_training_request(cfg)  # Destination must still not exist, even as an empty directory.
    print('B/SEED23 PREFLIGHT: PASS', flush=True)
    print('Split55=480/120; model seed23; LAB-CLAHE clip2/tile8 applied offline ONCE.', flush=True)
    print('U-Net / CE_DiceLoss / 512 / batch4 / 70 epochs; planned attempts=120/epoch, 8400 total.', flush=True)
    print('New destination: ' + str(Path(cfg.save_dir).resolve()), flush=True)
    print('Read-only only: no run created, no training, official-test evaluation or TTA.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

"""Read-only D/seed23 preflight by default. Full 70 epochs require --start-training70."""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'))
from utils.split_manifest import require,file_sha256,read_rows,manifest_indices
from utils.run_safety import check_training_request
from utils import d_fov_v3_provenance as d
from utils.d_fov_v3_reviewed_data import verify_dataset,resolve_project_path
from preprocess_d_fov_v3 import CONFIG,expected_config,raw_reference

RELEASE = ROOT/'artifacts/protocol/D_fov_v3_dataset_review_release_v1.json'
TRAIN_CONFIG = ROOT/'configs/frozen/D_illum_gamma_fov_v3_seed23_train.yaml'


def check_request(cfg):
    request=copy.deepcopy(cfg)
    request['save_dir']=str(resolve_project_path(cfg['save_dir']))
    check_training_request(request)


def preflight():
    with CONFIG.open(encoding='utf-8') as stream:cfg=YAML(typ='safe').load(stream)
    require(d.canonical(cfg)==d.canonical(expected_config(d.qc_evidence())), 'Prepared D config changed')
    cfg=copy.deepcopy(cfg)
    cfg.update(d_fov_v3_review_release='../artifacts/protocol/D_fov_v3_dataset_review_release_v1.json',
               d_fov_v3_review_release_sha256=file_sha256(RELEASE))
    check_request(cfg)
    require(not TRAIN_CONFIG.exists(), 'Training config already exists; do not overwrite or restart the run')
    folder=resolve_project_path(cfg['dataset']['path'])/'train'
    images=sorted((folder/'Original').glob('*.png'));masks=sorted((folder/'Ground truth').glob('*.png'))
    manifest=resolve_project_path(cfg['split_manifest'])
    references=read_rows(manifest/'dataset_order.csv')
    print('Checking D V3 package hashes, original GT and explicit 361_G input review...',flush=True)
    descriptor=verify_dataset(images,masks,references,cfg,require_training_authorization=False)
    train,val=manifest_indices(images,masks,raw_reference(cfg),verify_content=False)
    require(len(images)==600 and len(train)==480 and len(val)==120 and cfg['batch_size']==4 and
            cfg['epochs']==70 and cfg['seed']==23 and cfg['random_seed']==55,'D step budget/split/seed changed')
    import torch
    from utils.training_state import SELECTION
    require(torch.cuda.is_available(),'CUDA unavailable; do not launch full D on CPU')
    require(hasattr(torch.optim.Optimizer,'register_step_post_hook'),'Optimizer counter hook unavailable')
    require(SELECTION=='legacy rounded batch-pooled validation F1; strict greater-than','Checkpoint selection changed')
    check_request(cfg)
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch={torch.__version__}',flush=True)
    print('D/SEED23 TRAINING PREFLIGHT: PASS',flush=True)
    print('U-Net / CE_DiceLoss / 512 / batch4 / 70 epochs / split55 480-120 / seed23.',flush=True)
    print('Planned optimizer attempts: 120/epoch, 8400 total. No E sampling/augmentation or TTA.',flush=True)
    print('Original GT warnings and pending 361_G flag remain recorded; the exact RGB input review is bound separately.',flush=True)
    print('New run: '+str(resolve_project_path(cfg['save_dir'])),flush=True)
    print('Read-only preflight: no model/loader iteration, run/config creation, training or official-test performance.',flush=True)
    return cfg,descriptor


def write_training_config(cfg):
    require(cfg.get('d_training_gate')=='preprocessing_only','Unexpected prepared training gate')
    check_request(cfg)
    require(not TRAIN_CONFIG.exists(),'Training config exists; refusing overwrite')
    approved=copy.deepcopy(cfg)
    approved['d_training_gate']='explicit_training_authorization'
    with TRAIN_CONFIG.open('x',encoding='utf-8') as stream:YAML().dump(approved,stream)
    return TRAIN_CONFIG


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check-only',action='store_true')
    group.add_argument('--start-training70',action='store_true',help='Full D/seed23 training; explicit user approval required')
    args=parser.parse_args()
    cfg,_=preflight()
    if not args.start_training70:
        print('Training NOT started. --start-training70 is a separate long-running action requiring explicit approval.',flush=True)
        return 0
    path=write_training_config(cfg)
    print('EXPLICIT FULL D/SEED23 TRAINING START: 70 epochs; no official test or TTA.',flush=True)
    # The child changes cwd to benchmark. Pass a normalized absolute output
    # path, as in the completed B/C launches; never rely on a missing path's
    # Path.resolve() collapsing '..' on Windows.
    destination=os.path.normpath(str(resolve_project_path(cfg['save_dir'])))
    command=[sys.executable,'-B','-u',str(ROOT/'scripts/run_pilot.py'),'--config',str(path),
             '--save-dir',destination]
    return subprocess.call(command)


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'D PREFLIGHT/LAUNCH STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        sys.exit(1)

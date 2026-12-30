"""Read-only scientific/config/data contracts for the prospective E factorial runs."""
import copy
import json
from pathlib import Path
import sys
import hashlib

import cv2
import numpy as np
from PIL import Image
from ruamel.yaml import YAML

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark'));sys.path.insert(0,str(ROOT/'research/e_fov_v3_qc'))
from utils.split_manifest import manifest_indices,read_rows
from sampling import require,sha_file,quality_metadata,effective_policy,POLICIES
from data import array_sha

VERSION='E_factorial_v1'
BASE=ROOT/'configs/frozen/A_raw.yaml'
FREEZE=ROOT/'artifacts/protocol/E_factorial_v1'
PREPARED=ROOT/'configs/prepared/E_factorial_v1'
ARMS={
    'E1':dict(run='E1_quality_dnorm_v1',sampling=POLICIES[1],augmentation='none'),
    'E2':dict(run='E2_photo_fov_v3_v1',sampling=POLICIES[0],augmentation='photometry_v2_FOV_v3'),
    'E3':dict(run='E3_quality_photo_fov_v3_v1',sampling=POLICIES[1],augmentation='photometry_v2_FOV_v3')}
SEEDS=(23,42,7)
SPLIT_SHA='ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
QUALITY_SHA='2f157101f98ae6d3df834e6055a4c84c2583a4802c2a35f56abe8ee68f152aa9'


def photometric_runtime():
    import torch
    return dict(opencv=cv2.__version__,numpy=np.__version__,torch=str(torch.__version__),
                opencv_build_sha256=hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
                main_opencv_threads=cv2.getNumThreads())


def sources():
    paths=list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT/'research/e_fov_v3_qc/photometric_candidate.py',ROOT/'research/e_fov_v3_qc/candidate.py']
    return {p.relative_to(ROOT).as_posix():sha_file(p) for p in sorted(paths)}


def configuration(arm,seed,protocol_sha,component_sources,descriptor,gate='preparation_only'):
    require(arm in ARMS and seed in SEEDS and gate in ('preparation_only','explicit_training_authorization'),
            'Unsupported E arm/seed/execution gate')
    with BASE.open(encoding='utf-8') as stream:cfg=YAML(typ='safe').load(stream)
    cfg=copy.deepcopy(cfg);cfg['seed']=seed
    # Intentionally unsupported by legacy train_baseline: an old command must
    # fail rather than silently ignore the factorial sampler/photometry fields.
    cfg['dataset']['type']='FIVES_E_factorial_v1'
    cfg['dataset']['path']=str(ROOT/'data/FIVES');cfg['split_manifest']=str(ROOT/'data/splits/A_raw_seed23_split55')
    cfg['save_dir']=str(ROOT/'runs'/ARMS[arm]['run']/f'seed{seed}')
    cfg.update(e_version=VERSION,e_arm=arm,e_sampling=ARMS[arm]['sampling'],e_augmentation=ARMS[arm]['augmentation'],
        quality_csv=str(ROOT/'data/quality.csv'),quality_csv_sha256=QUALITY_SHA,
        e_sampling_descriptor=descriptor,e_training_gate=gate,
        e_protocol_file=str(FREEZE/'PROTOCOL.json'),e_protocol_sha256=protocol_sha,
        e_runtime_sources=component_sources,e_fov_bundle=str(FREEZE/'fov_bundle'))
    return cfg


def read_bundle(protocol,fit_names,check_files=True):
    folder=FREEZE/'fov_bundle';path=folder/'BUNDLE.json'
    require(sha_file(path)==protocol['FOV_bundle_manifest_sha256'],'Frozen FOV/alpha bundle changed')
    bundle=json.loads(path.read_text(encoding='utf-8'));records=bundle['records']
    require([r['file'] for r in records]==fit_names and bundle['n_images']==480 and
            bundle['alpha_arrays_match_original_QC_hashes'] is True,'FOV/alpha membership/provenance changed')
    if check_files:
        for r in records:
            for key,sha_key in (('mask','mask_png_sha256'),('alpha_file','alpha_file_sha256')):
                p=folder/r[key]
                require(p.resolve().is_relative_to(folder.resolve()) and not p.is_symlink() and
                        sha_file(p)==r[sha_key],'Frozen FOV/alpha file changed')
            with Image.open(folder/r['mask']) as im:mask=np.asarray(im)>127
            with np.load(folder/r['alpha_file'],allow_pickle=False) as saved:alpha=saved['alpha']
            require(mask.shape==(512,512) and alpha.shape==mask.shape and alpha.dtype==np.float32 and
                    array_sha(mask)==r['fov_trace']['mask_sha256'] and
                    array_sha(alpha)==r['fov_trace']['alpha_sha256'],'Frozen FOV/alpha arrays changed')
    return {r['file']:r for r in records}


def preflight(cfg,*,resume=None,verify_content=True):
    from runtime import verify_sources
    from utils.run_safety import check_training_request
    verify_sources(cfg)
    protocol=json.loads(Path(cfg['e_protocol_file']).read_text(encoding='utf-8'))
    require(protocol['version']==VERSION and protocol['method_frozen'] is True and
            protocol['GT_QC_status_preserved']=='BLOCKED_GT_REVIEW','Wrong E protocol/review status')
    require(protocol['photometric_runtime']==photometric_runtime(),'E photometric runtime changed')
    require(not (FREEZE/'INCOMPLETE.txt').exists(),'E preparation incomplete')
    require(cfg['e_runtime_sources']==sources(),'E component set/content changed')
    for relative,expected in protocol['evidence_sha256'].items():
        require(sha_file(ROOT/relative)==expected,f'Frozen E evidence changed: {relative}')
    images=sorted(str(p) for p in (ROOT/'data/FIVES/train/Original').glob('*.png'))
    masks=sorted(str(p) for p in (ROOT/'data/FIVES/train/Ground truth').glob('*.png'))
    require(len(images)==len(masks)==600,'Expected raw600 pairs')
    fit,val=manifest_indices(images,masks,cfg,verify_content=verify_content)
    names=[Path(p).name for p in images]
    metadata,normalized,base_descriptor=quality_metadata(cfg['quality_csv'],QUALITY_SHA,names,fit)
    weights,descriptor=effective_policy(fit,metadata,normalized,base_descriptor,cfg['e_sampling'])
    expected=configuration(cfg['e_arm'],cfg['seed'],cfg['e_protocol_sha256'],cfg['e_runtime_sources'],
                           descriptor,cfg['e_training_gate'])
    actual=copy.deepcopy(dict(cfg));actual.pop('dataset_provenance',None)
    require(actual==expected,'E config differs from frozen architecture/loss/optimizer/seeds/budget/intervention')
    require(len(fit)==480 and len(val)==120 and len(fit)//cfg['batch_size']==120 and
            cfg['epochs']==70 and cfg['tta'] is False,'E budget or evaluation separation changed')
    if resume is not None:require(cfg['e_training_gate']=='explicit_training_authorization','Unstarted E config cannot resume')
    check_training_request(cfg,resume=resume)
    fov_refs=read_bundle(protocol,[names[i] for i in fit],check_files=True)
    if verify_content:
        # Match the existing grayscale loader; alpha may only be discarded when fully opaque.
        for path in masks:
            with Image.open(path) as im:
                if 'A' in im.getbands():require(np.all(np.asarray(im.getchannel('A'))==255),'Nonopaque source GT')
    refs={r['file']:r for r in read_rows(Path(cfg['split_manifest'])/'dataset_order.csv')}
    print(f'{cfg["e_arm"]}/seed{cfg["seed"]} PREFLIGHT PASS: split55=480/120; attempts=120/epoch,8400 total.',flush=True)
    print(f'Sampling={cfg["e_sampling"]}; augmentation={cfg["e_augmentation"]}; no official test/TTA.',flush=True)
    print('Original GT/full512 retained; reviewed GT/FOV limitations preserved. No model/loader iteration.',flush=True)
    return dict(images=images,masks=masks,references=refs,fit_indices=fit,metadata=metadata,weights=weights,
                descriptor=descriptor,fov_refs=fov_refs,fov_root=Path(cfg['e_fov_bundle']))

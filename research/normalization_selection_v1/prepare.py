"""Freeze the normalization comparison before any real pilot or full training."""
from pathlib import Path
import copy,json,shutil
from research.normalization_selection_v1.common import ROOT,HERE,ART,OPS,read,sha,sources,configuration,verify_cfg,verify_files
from research.normalization_selection_v1.state import atomic_json

def prepare():
    if (HERE/'prepared').exists():raise FileExistsError('Prepared study already exists')
    check=read(ART/'REGRESSION_CHECKS.json')
    if check['status']!='PASS':raise ValueError('Regression checks not passed')
    plan=dict(version='normalization_selection_v1',question='Does ImageNet RGB channel standardization change validation Dice under matched plain U-Net++ training with corrected macro-Dice selection?',
        arms={'raw':'RGB /255 only','imagenet':'RGB /255 then channel (x-mean)/std; mean .485/.456/.406; std .229/.224/.225'},
        matrix=dict(seeds=[23,42,7],epochs=70,new_runs=6,attempts_each=8400,total_attempts=50400),
        shared=dict(architecture='plain U-Net++ ResNet34',loss='0.5 batch SoftDice +0.5 BCEWithLogits',image_size=512,resize='nearest for both image and GT',fit=480,validation=120,split_seed=55,batch=4,workers=2,AMP=True,optimizer='Adam lr1e-4 wd1e-5',scheduler='CosineAnnealingLR T_max70',augmentation='paired flips and rot90',initialization='same local ImageNet snapshot and within-seed RNG',
            selection='unrounded per-image validation macro Dice; strict greater-than; earliest tie',validation_order='same fixed seed56 permutation every epoch; all120 exactly once',probability='sigmoid under existing AMP policy; threshold .5; no 8-bit quantization in validation',checkpoint_storage='best/last journals plus final70 alias; periodic saving has no optimizer effect'),
        primary=dict(dataset='validation120',metric='macro Dice',contrast='imagenet minus raw',seeds='all three retained'),secondary=['bad28 and good92 Dice','precision/recall tradeoffs','per-seed effects','quality*disease conditional paired image bootstrap10000 seed20261203'],
        caveats=['Same validation selects epoch and measures effect: optimistic development evidence, not confirmatory test','No patient-level independence claim','Historical71 results stay frozen; new control is not silently substituted into old comparisons','Neither improvement nor publication novelty is assumed'],
        technical_pilot=dict(arms=2,seed=23,epochs_each=2,full_budget=False,decision='technical finite-loss/memory/throughput gates only; pilot validation scores do not select methods'),
        official_test=False,HRF=False,TTA=False,new_preprocessing_files=False)
    atomic_json(HERE/'PLAN.json',plan);(HERE/'prepared').mkdir();records=[]
    for kind in ('resource_pilot','full'):
        for seed in ((23,) if kind=='resource_pilot' else (23,42,7)):
            pair=[]
            for arm in ('raw','imagenet'):
                cfg=configuration(arm,seed,kind);verify_cfg(cfg)
                if Path(cfg['save_dir']).exists():raise FileExistsError('Run destination exists')
                cfg['study']['plan_sha256']=sha(HERE/'PLAN.json');p=HERE/'prepared'/f'{kind}_{arm}_s{seed}.json';atomic_json(p,cfg)
                records.append(dict(kind=kind,arm=arm,seed=seed,config=str(p),run=cfg['save_dir'],sha256=sha(p)))
                clone=copy.deepcopy(cfg);clone.pop('save_dir');clone['study'].pop('arm');clone['study'].pop('normalization');pair.append(clone)
            if pair[0]!=pair[1]:raise ValueError('Non-normalization within-seed difference')
    atomic_json(HERE/'prepared/MATRIX.json',dict(records=records,sources=sources(),plan_sha256=sha(HERE/'PLAN.json'),full_training_started=False))
    atomic_json(ART/'PREPARATION.json',dict(status='READY_FOR_TECHNICAL_PILOTS',configs=len(records),full_runs=6,pilot_runs=2,plan_sha256=sha(HERE/'PLAN.json'),sources=sources(),protected_originals=read(HERE/'FORK_PROVENANCE.json')['protected_originals'],disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,long_training_started=False))
    OPS.mkdir(parents=True,exist_ok=True)
    return dict(status='READY_FOR_TECHNICAL_PILOTS',configs=len(records))

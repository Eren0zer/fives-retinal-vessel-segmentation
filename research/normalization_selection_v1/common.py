"""Immutable study plan and matched configuration guards."""
from pathlib import Path
import json,hashlib,copy
from research.normalization_selection_v1.state import atomic_json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
ART=ROOT/'artifacts/normalization_selection_v1_2026-12-03';OPS=ROOT/'operations/normalization_selection_v1_2026-12-03'
ARMS=('raw','imagenet');SEEDS=(23,42,7)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def verify_files(files):
    for p,s in files.items():
        if sha(p)!=s:raise ValueError('Bound input/source changed: '+str(p))
def sources():
    base=read(ROOT/'artifacts/training_pipeline_audit_v1_2026-12-03/LINEAGE_AUDIT.json')['source_checks']
    result={str((ROOT/Path(p)).resolve()):v['actual'] for p,v in base.items()}
    result.update({str(p):sha(p) for p in HERE.glob('*.py')})
    return result

def verify_cfg(cfg):
    s=cfg['study'];kind=s['kind'];arm=s['arm']
    if arm not in ARMS or cfg['seed'] not in SEEDS or kind not in ('full','resource_pilot','synthetic'):raise ValueError('Study identity differs')
    if s['selection']!='macro_dice_unrounded' or s['validation_sampler_seed']!=56:raise ValueError('Selection protocol differs')
    if cfg['clahe'] or cfg['tta'] or cfg.get('quality_aug') or cfg['threshold']!=.5:raise ValueError('Image/evaluation policy differs')
    expected=(ROOT/'runs/norm_v1'/kind/arm/f's{cfg["seed"]}').resolve()
    if Path(cfg['save_dir']).resolve()!=expected and kind!='synthetic':raise ValueError('Wrong study destination')
    if kind!='synthetic':
        if cfg['size']!=512 or cfg['batch_size']!=4 or cfg['num_workers']!=2 or not cfg['amp']:raise ValueError('Runtime budget differs')
        if cfg['epochs']!=(70 if kind=='full' else 2):raise ValueError('Epoch budget differs')
        if cfg['optimizer']!={'type':'Adam','args':{'lr':.0001,'weight_decay':.00001}}:raise ValueError('Optimizer differs')
        if cfg['lr_scheduler']!={'type':'CosineAnnealingLR','args':{'T_max':70}}:raise ValueError('Scheduler differs')
        if s['normalization']!=({'mean':[.485,.456,.406],'std':[.229,.224,.225]} if arm=='imagenet' else None):raise ValueError('Transform parameters differ')
    verify_files(s['sources'])

def configuration(arm,seed,kind):
    from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
    old=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
    init=old.pop('quality')['initialization'];contract=load_frozen_contract(ROOT)
    old.update(seed=seed,seeds=list(SEEDS),epochs=70 if kind=='full' else 2,save_period=70,
        save_dir=str(ROOT/'runs/norm_v1'/kind/arm/f's{seed}'))
    anchor=ROOT/f'runs/Q_quality_conditioning_v1/architecture_validation_v1/UnetPlusPlus/A2/seed{seed}'
    baseline=read(anchor/'training_summary.json')
    old['study']=dict(version='normalization_selection_v1',kind=kind,arm=arm,selection='macro_dice_unrounded',
        validation_sampler_seed=56,normalization={'mean':[.485,.456,.406],'std':[.229,.224,.225]} if arm=='imagenet' else None,
        initialization=init,archived_control=str(anchor),baseline_traces=baseline['traces'] if 'traces' in baseline else next(r['traces'] for r in read(ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json')['records'] if r['arm']=='A2' and r['seed']==seed),expected_initialization=baseline['base_initialization_sha256'],expected_rng=baseline['post_initialization_rng_sha256'],positive_weights=list(contract.positive_weights),sources=sources(),gate='preparation_only')
    return old

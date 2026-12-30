"""Bind six full configurations and two technical pilots to the earlier design."""
import copy
from pathlib import Path
from research.final_eval_v1.common import read, write, sha, fresh, require
from research.quality_conditioning_v1.full_v1 import contract as main
from research.quality_conditioning_v1.integration_v1.contract import verify_initialization
from utils.training_state import canonical_config

ROOT, HERE = main.ROOT, Path(__file__).resolve().parent
ARMS, SEEDS = ('A2','QP'), (23,42,7)
RUNS = ROOT / 'runs/Q_quality_conditioning_v1/architecture_validation_v1/UnetPlusPlus'
PILOTS = ROOT / 'runs/Q_quality_conditioning_v1/architecture_validation_v1/pilot_v1'


def execution_sources():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(HERE.glob('*.py'))}


def verify_design():
    main.verify_protocol()
    anchor = read(HERE/'FREEZE.json')
    require(sha(HERE/'PLAN.json') == anchor['PLAN_sha256'] and
            sha(HERE/'PLAN.md') == anchor['PLAN_md_sha256'], 'Earlier architecture design changed')
    plan = read(HERE/'PLAN.json')
    require(plan['main_protocol_sha256'] == sha(main.PROTOCOL/'PROTOCOL.json'), 'Protocol differs')
    fresh(plan['sources']['installed_implementation'])
    require(plan['arms'].keys() == set(ARMS) and plan['seeds'] == list(SEEDS), 'Design matrix differs')
    return plan


def configuration(arm, seed, kind='full'):
    require(arm in ARMS and type(seed) is int and seed in SEEDS and kind in ('full','pilot'),
            'Unknown architecture arm/seed/kind')
    require(kind != 'pilot' or seed == 23, 'Only seed23 technical pilots were prepared')
    verify_design()
    cfg = copy.deepcopy(main.load_prepared(main.HERE/'configs'/f'{arm}_seed{seed}.json'))
    cfg.update(model={'type':'QualityUnetPlusPlus','args':{}}, epochs=70 if kind=='full' else 2,
               save_dir=str((RUNS if kind=='full' else PILOTS)/arm/f'seed{seed}'))
    cfg['quality'].update(architecture='UnetPlusPlus', architecture_kind=kind,
        architecture_plan_sha256=sha(HERE/'PLAN.json'),
        architecture_freeze_sha256=sha(HERE/'FREEZE.json'),
        architecture_execution_sources=execution_sources(),
        execution_kind='architecture_full' if kind=='full' else 'architecture_pilot',
        training_gate='preparation_only', worker_entry='architecture_minimal_windows_spawn_v1',
        budget_note='70 epochs/8400 attempts' if kind=='full' else 'Technical pilot only:2 epochs/240 attempts;T_max70')
    return cfg


def verify_runtime_sources(cfg):
    main.verify_runtime_sources(cfg)
    q=cfg['quality']
    require(q['architecture_execution_sources'] == execution_sources(), 'Architecture execution sources changed')
    require(q['architecture_plan_sha256'] == sha(HERE/'PLAN.json') and
            q['architecture_freeze_sha256'] == sha(HERE/'FREEZE.json'), 'Architecture plan changed')
    fresh(read(HERE/'PLAN.json')['sources']['installed_implementation'])


def verify_configuration(cfg, *, authorized=False):
    q=cfg['quality']
    expected=configuration(q['arm'],cfg['seed'],q['architecture_kind'])
    if authorized:
        expected['quality']['training_gate']='explicit_training_authorization'
    require(canonical_config(cfg)==canonical_config(expected), 'Architecture configuration differs from fixed contract')
    verify_runtime_sources(cfg)
    verify_initialization(q['initialization'])


def prepare_matrix():
    destination=HERE/'configs'
    require(not destination.exists(), 'Prepared configuration directory already exists')
    configs=[(a,s,k,configuration(a,s,k)) for k in ('full','pilot')
             for s in (SEEDS if k=='full' else (23,)) for a in ARMS]
    require(all(not Path(c['save_dir']).exists() for _,_,_,c in configs), 'Planned run already exists')
    destination.mkdir()
    records=[]
    for arm,seed,kind,cfg in configs:
        path=destination/f'{kind}_{arm}_seed{seed}.json'
        write(path,cfg)
        records.append(dict(arm=arm,seed=seed,kind=kind,config=str(path),sha256=sha(path),run=cfg['save_dir']))
    write(destination/'MATRIX.json',dict(records=records,execution_sources=execution_sources(),training_started=False))
    return records


def load_prepared(path):
    path=Path(path).resolve()
    matrix=read(HERE/'configs/MATRIX.json')
    matches=[r for r in matrix['records'] if Path(r['config']).resolve()==path]
    require(len(matches)==1 and matches[0]['sha256']==sha(path), 'Unprepared or modified config')
    require(matrix['execution_sources']==execution_sources(), 'Prepared execution sources changed')
    cfg=read(path)
    verify_configuration(cfg)
    return cfg


def require_readiness(kind):
    cpu=read(HERE/'validation_cpu_v1.json')
    require(cpu['status']=='PASS' and cpu['source_files']==execution_sources(), 'Matching CPU validation required')
    if kind=='full':
        resource=read(HERE/'RESOURCE_READINESS.json')
        require(resource['status']=='PASS' and resource['source_files']==execution_sources(),
                'Both matching 512/batch4 CUDA pilots must pass first')
        fresh(resource['evidence_files'])

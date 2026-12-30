"""Shared constants and fail-closed, immutable artifact helpers."""
import csv, hashlib, importlib.metadata, json, os, sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BENCH=ROOT/'benchmark'
sys.path.insert(0,str(BENCH))
ARMS=('A','B','C','D','E1','E2','E3')
SEEDS=(23,42,7)
PRIMARY=('B','C','D','E3')
FOLDERS=dict(A='A_raw',B='B_lab_clahe',C='C_green_clahe',D='D_illum_gamma_fov_v3',E1='E1_quality_dnorm_v1',E2='E2_photo_fov_v3_v1',E3='E3_quality_photo_fov_v3_v1')
SPLIT_SHA='ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
QUALITY_SHA='2f157101f98ae6d3df834e6055a4c84c2583a4802c2a35f56abe8ee68f152aa9'
E_SHA='e8ca9dd5fa2ee2339c517d3a3a2acc34066c729c345de77f02db9347a146765a'
EXCLUDE={'23_A.png','48_A.png'}
PREPARATION=ROOT/'artifacts/final_preparation_v1'
INPUTS=ROOT/'artifacts/final_inputs_v1'
OUTPUTS=ROOT/'artifacts/final_evaluation_v1'
def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)
def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csv_write(path,data):
    require(bool(data),'Empty CSV output')
    with Path(path).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def resolve(path):
    p=Path(path)
    return Path(os.path.normpath(os.path.abspath(p if p.is_absolute() else BENCH/p)))
@contextmanager
def benchmark_cwd():
    old=Path.cwd();os.chdir(BENCH)
    try:yield
    finally:os.chdir(old)
def sources():
    paths=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'README.md',ROOT/'FIVES_BILIMSEL_PROTOKOL.md',ROOT/'artifacts/protocol/E_factorial_v1/PROTOCOL.json']
    paths += [file for area in ('benchmark','scripts','research/e_factorial_v1','research/e_fov_v3_qc') for file in (ROOT/area).rglob('*.py')]
    return {str(p.resolve()):sha(p) for p in sorted(paths)}
def fresh(mapping):
    for p,h in mapping.items():require(Path(p).is_file() and sha(p)==h,'Pinned file changed: '+p)
def versions():
    return {p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-image','torch','torchvision','segmentation-models-pytorch','ttach','ruamel.yaml')}
def run_path(arm,seed):
    folder=FOLDERS[arm]
    if seed==7 and arm=='D':folder='D_illum_gamma_fov_v3_restart_v1'
    if seed==7 and arm=='E3':folder='E3_quality_photo_fov_v3_restart_v1'
    return ROOT/'runs'/folder/f'seed{seed}'
def validate_metadata(data):
    require(bool(data) and len({r['file'] for r in data})==len(data),'Missing/duplicate metadata')
    for r in data:
        require(Path(r['file']).name==r['file'] and '\\' not in r['file'] and '/' not in r['file'],'Unsafe filename')
        require(r['disease'] in ('A','D','G','N') and Path(r['file']).stem.rsplit('_',1)[-1]==r['disease'],'Disease/filename mismatch')
        bits=[int(r[k]) for k in ('IC','Blur','LC')]
        require(all(str(r[k]) in ('0','1') for k in ('IC','Blur','LC','any_bad')) and int(r['score'])==sum(bits) and int(r['any_bad'])==int(min(bits)==0),'Invalid quality labels')
def plan_body(test_metadata):
    return dict(version='final_eval_v1',status='prepared; explicit official-test authorization still required',arms=list(ARMS),seeds=list(SEEDS),checkpoint_selection='legacy rounded batch-pooled validation F1; strict greater-than',cohorts={'deduplicated':198,'full':200},excluded=sorted(EXCLUDE),primary=dict(metric='dice',stratum='any_bad=1',n_images=67,contrasts=[a+'-A' for a in PRIMARY],two_sided_alpha=.05,correction='Holm, fixed four comparisons, zero effects retained',sign_flip_replicates=100000,sign_flip_seed=0,tail='abs(mean); (b+1)/(R+1); image signs shared by three seeds and comparisons',bootstrap_replicates=10000,bootstrap_seed=0,bootstrap='paired images within disease; pointwise percentile 95%; all arms/seeds use same indices',batch=1024),secondary=dict(strata=['all','good','bad_any','IC_0','Blur_0','LC_0','disease','quality*disease'],metrics=['dice','cldice'],factorial={'S':'((E1-A)+(E3-E2))/2','U':'((E2-A)+(E3-E1))/2','I':'E3-E1-E2+A'},disease_standardization='equal 1/4, secondary; no silent missing-cell averaging',quality_gap='good-bad; reduction=delta_bad-delta_good',bootstrap='paired within quality*disease; same image vectors for all arms/seeds',p_values='none beyond fixed primary four',single_image_cells='estimate only; CI unavailable; sparse n<10 flagged'),inference=dict(size=512,resize='nearest',input='RGB uint8 /255 -> float32; no new normalization',GT='original full frame; nearest; >127',probability='sigmoid; round(prob*255) uint8 PNG; /255 >=0.5',threshold=.5,batch=1,autocast='CUDA only',tta='F(A) only: same A checkpoints, D4(8)*scales(.75,1,1.25)=24; inverse then probability mean',no_test_time_E_augmentation=True),limitations=['Natural quality is observational and confounded with disease','No patient IDs: image independence unverified','Bootstrap conditional on these three fitted models','Sign-flip null requires image-level sign exchangeability/symmetry','No noninferiority/equivalence margin','Historical A/23 has incomplete source/counter provenance; no invented history','Negative findings retained; no outcome-based method/seed/cohort selection'],test_metadata=test_metadata,official_test_run=False)
def verify_plan(path=PREPARATION/'PLAN.json'):
    plan=read(path);anchor=read(Path(path).parent/'FREEZE.json');require(anchor['PLAN_sha256']==sha(path),'Frozen plan changed')
    for key,value in plan_body(plan['test_metadata']).items():require(plan[key]==value,'Prespecified plan field changed: '+key)
    require(plan['versions']==versions(),'Analysis dependencies changed');fresh(plan['source_files']);fresh(plan['registry_files']);return plan

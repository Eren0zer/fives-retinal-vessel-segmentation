"""D V3 train600 producer. Default is metadata-only preflight; execution is explicit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import cv2
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmark'))
from utils.split_manifest import file_sha256, read_rows, require, manifest_indices
from utils.d_fov_v3_provenance import (METHOD, recipe, identity, transform,
    critical_flags, qc_evidence, fit_fov_hashes, canonical)
from utils.data_provenance import json_hash

SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
CONFIG = ROOT/'configs/prepared/D_illum_gamma_fov_v3.yaml'
DESTINATION = ROOT/'data/FIVES_illum_gamma_fov_v3'


def expected_config(evidence):
    with (ROOT/'configs/frozen/D_illum_gamma.yaml').open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    cfg = copy.deepcopy(cfg)
    cfg['dataset']['path'] = '../data/FIVES_illum_gamma_fov_v3'
    cfg['save_dir'] = '../runs/D_illum_gamma_fov_v3/seed23/'
    cfg.update(preprocessing_id=METHOD, preprocessing_spec=recipe(),
               preprocessing_qc_decision_sha256=evidence['decision_sha256'],d_training_gate='preprocessing_only')
    return cfg


def raw_reference(cfg):
    return dict(split_manifest=str((ROOT/'benchmark'/cfg['split_manifest']).resolve()),
        split_manifest_sha256=cfg['split_manifest_sha256'],random_seed=55,
        preprocessing_id='raw',clahe=False)


def layout(source_root, destination_root, reference, expected_count, verify_content):
    source_root,destination_root=Path(source_root).resolve(),Path(destination_root).resolve()
    require(not destination_root.exists(), 'Destination root exists; no overwrite/reuse')
    require(not destination_root.is_relative_to(source_root) and not source_root.is_relative_to(destination_root),
            'Source/destination ancestor overlap')
    for protected in ('runs','backups','data/FIVES','data/splits'):
        require(not destination_root.is_relative_to((ROOT/protected).resolve()), 'Protected destination')
    source=source_root/'train'
    images=sorted((source/'Original').glob('*.png'));masks=sorted((source/'Ground truth').glob('*.png'))
    require(len(images)==len(masks)==expected_count and expected_count>0,'Unexpected source count')
    require(all(not p.is_symlink() and p.resolve().is_relative_to(source_root) for p in images+masks),
            'Redirected raw source')
    train_idx,val_idx=manifest_indices(images,masks,copy.deepcopy(reference),verify_content=verify_content)
    rows=read_rows(Path(reference['split_manifest'])/'dataset_order.csv')
    return source_root,destination_root,rows,{rows[i]['file'] for i in train_idx},{rows[i]['file'] for i in val_idx}


def process_one(job):
    source,destination,row,fov_hash,version=job
    require(identity()==version,'D V3 worker code/dependency identity changed')
    name=row['file'];ip=source/'train/Original'/name;mp=source/'train/Ground truth'/name
    require(file_sha256(ip)==row['image_sha256'] and file_sha256(mp)==row['mask_sha256'],
            'Frozen raw source changed before D V3 transformation')
    bgr=cv2.imread(str(ip),cv2.IMREAD_COLOR)
    require(bgr is not None,'Unreadable RGB')
    result,trace=transform(bgr)  # Only original RGB; no GT pixels enter the transformation.
    if fov_hash is not None:
        require(trace['mask_sha256']==fov_hash,'Fit480 FOV differs from reviewed native mask')
    ok,encoded=cv2.imencode('.png',result,[cv2.IMWRITE_PNG_COMPRESSION,3])
    require(ok,'D V3 PNG encoding failed')
    image_out=destination/'train/Original'/name;mask_out=destination/'train/Ground truth'/name
    with image_out.open('xb') as stream:stream.write(encoded.tobytes())
    with mp.open('rb') as incoming,mask_out.open('xb') as outgoing:shutil.copyfileobj(incoming,outgoing)
    require(file_sha256(ip)==row['image_sha256'] and file_sha256(mp)==row['mask_sha256'] and
            file_sha256(mask_out)==row['mask_sha256'],'D V3 source/GT changed')
    require(identity()==version,'D V3 worker source changed during transformation')
    return name,dict(raw_image_sha256=row['image_sha256'],raw_mask_sha256=row['mask_sha256'],
        image_sha256=file_sha256(image_out),mask_sha256=file_sha256(mask_out),shape=list(result.shape),
        fov_trace=trace,reference_partition='reviewed_fit480' if fov_hash is not None else 'validation',
        validation_FOV_review=[] if fov_hash is not None else critical_flags(trace))


def prepare(source_root,destination_root,reference,*,expected_count,fit_hashes,evidence,workers=0):
    require(type(workers) is int and workers>=0,'Invalid worker count')
    source,destination,rows,train_names,val_names=layout(source_root,destination_root,reference,expected_count,True)
    require(set(fit_hashes)==train_names,'QC FOV map differs from frozen training membership')
    version=identity();spec=recipe()
    reference_hash=file_sha256(Path(reference['split_manifest'])/'dataset_order.csv')
    split_hash=file_sha256(Path(reference['split_manifest'])/'split.json')
    require(split_hash==reference['split_manifest_sha256'],'Split changed')
    destination.mkdir(parents=True,exist_ok=False);folder=destination/'train';folder.mkdir()
    marker=folder/'INCOMPLETE.txt';marker.write_text('D V3 incomplete; no training or reuse.\n',encoding='utf-8')
    (folder/'Original').mkdir();(folder/'Ground truth').mkdir()
    jobs=[(source,destination,row,fit_hashes.get(row['file']),version) for row in rows]
    results={}
    def collect(iterator):
        for i,(name,record) in enumerate(iterator,1):
            results[name]=record
            if i%50==0 or i==len(rows):print(f'D V3 preprocessed {i}/{len(rows)} (train600 source split)',flush=True)
    if workers:
        with ProcessPoolExecutor(max_workers=workers) as pool:collect(pool.map(process_one,jobs,chunksize=1))
    else:collect(map(process_one,jobs))
    require(set(results)=={r['file'] for r in rows},'Incomplete D V3 output')
    for row in rows:
        name=row['file'];r=results[name]
        require(file_sha256(source/'train/Original'/name)==row['image_sha256'] and
                file_sha256(source/'train/Ground truth'/name)==row['mask_sha256'] and
                file_sha256(folder/'Original'/name)==r['image_sha256'] and
                file_sha256(folder/'Ground truth'/name)==row['mask_sha256'],'D V3 content changed before publication')
    require(identity()==version and
            file_sha256(Path(reference['split_manifest'])/'dataset_order.csv')==reference_hash and
            file_sha256(Path(reference['split_manifest'])/'split.json')==split_hash,'D V3 source/split changed')
    require(qc_evidence()==evidence,'QC evidence changed before publication')
    pending={name:r['validation_FOV_review'] for name,r in results.items() if r['validation_FOV_review']}
    metadata=dict(schema_version=1,status='verified',complete=True,split='train',
        created_utc=datetime.now(timezone.utc).isoformat(),source_root=str(source),
        recipe=spec,recipe_sha256=json_hash(spec),transform=version,source_count=len(rows),selected_count=len(rows),
        reference_dataset_order_sha256=reference_hash,reference_split_sha256=split_hash,
        files=results,qc_evidence=evidence,pending_validation_FOV_review=pending,
        QC_status='PENDING_VALIDATION_FOV_REVIEW' if pending else 'CONTENT_VERIFIED',
        training_started=False,mask_policy='Independent byte-identical copies; original GT artifacts retained')
    path=folder/'preprocessing.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(metadata,stream,sort_keys=True,indent=2,allow_nan=False)
    marker.unlink()
    return path


def preflight(config_path=CONFIG):
    evidence=qc_evidence();fit,evidence2=fit_fov_hashes()
    require(evidence==evidence2,'QC evidence changed')
    with Path(config_path).open(encoding='utf-8') as stream:cfg=YAML(typ='safe').load(stream)
    require(canonical(cfg)==canonical(expected_config(evidence)),'D V3 staged config differs')
    require(cfg['split_manifest_sha256']==SPLIT_HASH,'Unexpected frozen split')
    require(not (ROOT/'benchmark'/cfg['save_dir']).resolve().exists(),'D V3 run directory already exists')
    raw=raw_reference(cfg)
    _,_,rows,fit_names,val_names=layout(ROOT/'data/FIVES',DESTINATION,raw,600,False)
    require(len(fit_names)==480 and len(val_names)==120 and set(fit)==fit_names,'Expected original split55 480/120')
    print('D V3 PREPROCESSING PREFLIGHT: PASS',flush=True)
    print('Same U-Net/loss/Adam/scheduler/512/batch4/70 epochs and split55/seed23; new method/data/run IDs.',flush=True)
    print('Original GT retained; GT-QC BLOCKED report preserved with a separate preparation decision.',flush=True)
    print('Metadata-only: no source image/GT decoding, output creation, training or test performance.',flush=True)
    return raw,fit,evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check-only',action='store_true')
    group.add_argument('--execute-train600',action='store_true',help='Explicit full source-train preprocessing; obtain user approval first')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    require(1<=args.workers<=4,'CLI workers must be 1..4')
    reference,fit,evidence=preflight()
    if not args.execute_train600:
        print('No preprocessing executed. --execute-train600 requires a separately approved command.',flush=True)
        return
    print(f'EXPLICIT TRAIN600 PREPROCESSING START: workers={args.workers}; CPU only; no model training.',flush=True)
    path=prepare(ROOT/'data/FIVES',DESTINATION,reference,expected_count=600,fit_hashes=fit,
                 evidence=evidence,workers=args.workers)
    require(qc_evidence()==evidence,'QC evidence changed during preprocessing')
    meta=json.loads(path.read_text(encoding='utf-8'))
    print(f'D V3 PREPROCESSING CONTENT VERIFIED\nManifest: {path}\nSHA256: {file_sha256(path)}',flush=True)
    print('Pending validation FOV review: '+str(meta['pending_validation_FOV_review']),flush=True)
    print('The prepared config remains preprocessing-only; training requires a separate authorization/config.',flush=True)
    print('No training, prediction, official-test evaluation or TTA was run.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        print('Incomplete new output is retained; no overwrite, reuse or fallback.',file=sys.stderr,flush=True)
        sys.exit(1)

"""Prepare frozen E method inputs/configs only. No model or training entry calls."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from ruamel.yaml import YAML

import contract as c
from sampling import require,sha_file,quality_metadata,effective_policy
from data import array_sha,frozen_photometry
from utils.split_manifest import manifest_indices,read_rows

ROOT=c.ROOT
RGB_AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1'
PHOTO_QC=ROOT/'artifacts/qc/E_candidate_train_v2_fov_v3_v1'
KNOWN={
 'artifacts/qc/E_fov_v3_train16_v1/QC_ONLY.json':'535a17dd60fc30b4f9b2405735f81282a26322f9aee0f76c4a0ba9cc8e80dc9e',
 'artifacts/qc/E_fov_v3_train480_rgb_audit_v1/AUDIT_ONLY.json':'050c555e9b4b621e6877a3e0cbe9eb9c801c6bddf06192944a15fc4e62b8c897',
 'artifacts/qc/E_fov_v3_train480_gt_audit_v1/GT_QC_ONLY.json':'2a7a4f2b050c951f7fcf987ab2cc4af3e33ab2e0d032947c8e9edae0ed209fae',
 'artifacts/qc/E_candidate_train_v2_fov_v3_v1/QC_ONLY.json':'cdc56d26b6a443c1fa0748b1bf7103790a11f8c30eaf0a43369bbe2f1503b53c'}


def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def run():
    require(not c.FREEZE.exists() and not c.PREPARED.exists(),'E frozen preparation/config folder exists; no overwrite')
    for relative,expected in KNOWN.items():require(sha_file(ROOT/relative)==expected,'Accepted QC evidence changed')
    evidence=dict(KNOWN)
    for name in ('E_fov_v3_train16_v1','E_fov_v3_train480_rgb_audit_v1','E_fov_v3_train480_gt_audit_v1',
                 'E_candidate_train_v2_fov_v3_v1'):
        review=ROOT/f'artifacts/qc/{name}_review';integrity=review/'integrity.json'
        if integrity.exists():
            obj=json.loads(integrity.read_text(encoding='utf-8'))
            for field in ('review_sha256','review_outputs_sha256'):
                for relative,expected in obj.get(field,{}).items():
                    require(sha_file(review/relative)==expected,'Accepted visual review evidence changed')
            evidence[integrity.relative_to(ROOT).as_posix()]=sha_file(integrity)
        path=review/'REVIEW.md'
        if path.exists():evidence[path.relative_to(ROOT).as_posix()]=sha_file(path)
    evidence['configs/frozen/A_raw.yaml']=sha_file(c.BASE)
    evidence['FIVES_BILIMSEL_PROTOKOL.md']=sha_file(ROOT/'FIVES_BILIMSEL_PROTOKOL.md')
    identity=json.loads((ROOT/'runs/D_illum_gamma_fov_v3/seed23/run_identity.json').read_text(encoding='utf-8'))
    require(all(sha_file(ROOT/p)==h for p,h in identity['source_sha256'].items()),'Historical A-D baseline sources changed')
    manifest=ROOT/'data/splits/A_raw_seed23_split55';order=read_rows(manifest/'dataset_order.csv')
    names=[r['file'] for r in order]
    fit,val=manifest_indices(names,names,dict(split_manifest=str(manifest),split_manifest_sha256=c.SPLIT_SHA,
                                             random_seed=55),verify_content=False)
    metadata,normalized,descriptor=quality_metadata(ROOT/'data/quality.csv',c.QUALITY_SHA,names,fit)
    require(descriptor['disease_counts']=={'A':{'good':109,'bad':14},'D':{'good':81,'bad':34},
                                         'G':{'good':61,'bad':61},'N':{'good':116,'bad':4}},
            'Frozen fit480 disease/quality cohort differs')
    audit=json.loads((RGB_AUDIT/'AUDIT_ONLY.json').read_text(encoding='utf-8'))
    require(sha_file(RGB_AUDIT/'records.json')==audit['output_sha256']['records.json'],'FOV records changed')
    refs=json.loads((RGB_AUDIT/'records.json').read_text(encoding='utf-8'))
    require([r['file'] for r in refs]==[names[i] for i in fit],'FOV membership/order changed')
    c.FREEZE.mkdir(exist_ok=False);marker=c.FREEZE/'INCOMPLETE.txt'
    marker.write_text('E preparation incomplete; no training.\n',encoding='utf-8')
    bundle=c.FREEZE/'fov_bundle';bundle.mkdir();(bundle/'masks').mkdir();(bundle/'alphas').mkdir()
    frozen=[]
    for index,ref in enumerate(refs,1):
        source=RGB_AUDIT/ref['mask']
        require(sha_file(source)==ref['mask_png_sha256'],'Original FOV PNG changed')
        with Image.open(source) as im:mask=np.asarray(im)>127
        require(array_sha(mask)==ref['fov_trace']['mask_sha256'],'Original bool FOV changed')
        distance=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
        t=np.clip(distance/8.,0.,1.);alpha=(t*t*(3.-2.*t)).astype(np.float32);alpha[~mask]=0.
        # One attempt, exact previous QC hash required. Never retry/round/change execution settings to force a match.
        require(array_sha(alpha)==ref['fov_trace']['alpha_sha256'],
                f'QC alpha not exactly reproduced: {ref["file"]}; stop without alternative')
        with source.open('rb') as incoming,(bundle/ref['mask']).open('xb') as outgoing:outgoing.write(incoming.read())
        item=copy.deepcopy(ref);item['alpha_file']=f'alphas/{Path(ref["file"]).stem}.npz'
        with (bundle/item['alpha_file']).open('xb') as stream:np.savez_compressed(stream,alpha=alpha)
        item['alpha_file_sha256']=sha_file(bundle/item['alpha_file']);frozen.append(item)
        if index%80==0:print(f'Frozen exact FOV/float32 alpha {index}/480',flush=True)
    write(bundle/'BUNDLE.json',dict(version='E_fixed_RGB_FOV_alpha_v1',n_images=480,records=frozen,
        source_RGB_audit_sha256=KNOWN['artifacts/qc/E_fov_v3_train480_rgb_audit_v1/AUDIT_ONLY.json'],
        alpha_arrays_match_original_QC_hashes=True,original_opencv_threads=cv2.getNumThreads(),
        reason='Exact QC float32 arrays avoid parallel distanceTransform ULP differences in workers; no severity/FOV/math change.'))
    # Production arithmetic must reproduce all16 natural (non-overridden) QC draws, not just a synthetic fixture.
    import photometric_candidate as photo
    photo_meta=json.loads((PHOTO_QC/'QC_ONLY.json').read_text(encoding='utf-8'))
    photo_records=json.loads((PHOTO_QC/'records.json').read_text(encoding='utf-8'))
    frozen_by_name={r['file']:r for r in frozen};replayed=0
    for r in photo_records:
        if r['group']!='independent':continue
        stem=Path(r['file']).stem;path=PHOTO_QC/f'images/{stem}_raw512.png'
        require(sha_file(path)==photo_meta['output_sha256'][path.relative_to(PHOTO_QC).as_posix()],'QC original PNG changed')
        with Image.open(path) as im:rgb=np.asarray(im.convert('RGB')).copy()
        ref=frozen_by_name[r['file']]
        result,trace=frozen_photometry(rgb,generator=photo.load_photometry().restore_rng(r['trace']['rng_before']),
                                      reference=ref,mask_path=bundle/ref['mask'])
        require(array_sha(result)==r['result_sha256'] and
                photo.sampled_trace(trace['legacy_arithmetic_trace'])==photo.sampled_trace(r['trace']),
                'Frozen training arithmetic differs from natural QC draw')
        replayed+=1
    require(replayed==16,'Independent QC replay count differs')
    protocol=dict(version=c.VERSION,created_utc=datetime.now(timezone.utc).isoformat(),method_frozen=True,
        approval_context='User said devam et after explicit proposal to freeze E_v2 + FOV_v3 and implement E1/E2/E3 infrastructure.',
        training_authorized=False,official_test_authorized=False,evidence_sha256=evidence,
        photometric_runtime=c.photometric_runtime(),
        FOV_bundle_manifest_sha256=sha_file(bundle/'BUNDLE.json'),GT_QC_status_preserved='BLOCKED_GT_REVIEW',
        GT_limitations='5373 deep GT pixels on frame lines;14 peripheral tips. Original GT/full512 retained, no cleanup/crop/exclusion.',
        arms=c.ARMS,seeds=list(c.SEEDS),split55_sha256=c.SPLIT_SHA,quality_csv_sha256=c.QUALITY_SHA,
        sampler_formula='Nd/(n_good_d+3*n_bad_d) * (3 if any_bad else 1), fit480 only',
        replacement_limitation='S is the joint quality-weighting+replacement policy, not isolated weighting effect.',
        rng=dict(sampler='independent Torch seed model_seed+1',loader='model_seed+2',
            augmentation='SHA256(E_photo_rng_v1|model_seed|epoch|draw_position|file), first8bytes little endian',
            geometry='original worker/default Torch flips+rot90 stream; no photometric consumption',
            resume='original model/optimizer/scheduler/scaler/RNG plus committed E audit history; no U-Net bitwise guarantee'),
        planned_attempts_per_epoch=120,total_planned_attempts=8400,AMP_skip_compensation=False,
        exact_natural_QC_replays=replayed,disease_normalized_descriptor=descriptor,
        historical_A='Protected unchanged; no exact historical reproduction claim.',
        raw_primary_evaluation='full512, unchanged GT; no official test computed before overall protocol freeze')
    write(c.FREEZE/'PROTOCOL.json',protocol);protocol_sha=sha_file(c.FREEZE/'PROTOCOL.json')
    components=c.sources();c.PREPARED.mkdir(exist_ok=False);configs={}
    for arm in c.ARMS:
        _,effective=effective_policy(fit,metadata,normalized,descriptor,c.ARMS[arm]['sampling'])
        for seed in c.SEEDS:
            cfg=c.configuration(arm,seed,protocol_sha,components,effective)
            path=c.PREPARED/f'{arm}_seed{seed}.yaml'
            with path.open('x',encoding='utf-8') as stream:YAML().dump(cfg,stream)
            configs[path.relative_to(ROOT).as_posix()]=sha_file(path)
    write(c.FREEZE/'PREPARED.json',dict(status='prepared_only',training_started=False,
        protocol_sha256=protocol_sha,runtime_sources=components,configs_sha256=configs,
        frozen_bundle_sha256=protocol['FOV_bundle_manifest_sha256'],exact_natural_QC_replays=16))
    require(all(sha_file(ROOT/p)==h for p,h in evidence.items()),'Evidence changed during freezing')
    marker.unlink()
    print('E FACTORIAL PREPARATION COMPLETE: nine prepared configs; no run/model/training/test.',flush=True)
    print('Protocol SHA256: '+protocol_sha,flush=True)
    print(json.dumps(descriptor,indent=2),flush=True)


if __name__=='__main__':
    try:run()
    except Exception as exc:
        print(f'E PREPARATION STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

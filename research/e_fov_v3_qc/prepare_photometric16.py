"""Replay all88 immutable V2 QC draws with ONLY the reviewed candidate FOV changed."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import candidate
import photometric_candidate as photo
from prepare_train16 import verify_old, OLD

ROOT=candidate.ROOT
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
from ed_qc_common import (load_selection,read_pair,source_snapshot,array_hash,begin_output,finish_output,
    write_json,write_page,save_png,board,zoom,contour_overlay,require,file_sha256)

OUT=ROOT/'artifacts/qc/E_candidate_train_v2_fov_v3_v1'
FOV_AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1'
GT_AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_gt_audit_v1/GT_QC_ONLY.json'
GT_REVIEW=ROOT/'artifacts/qc/E_fov_v3_train480_gt_audit_v1_review'


def load_rgb(path):
    bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape==(512,512,3),'Invalid bound QC RGB')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def run():
    require(not OUT.exists(),'New photometric QC output exists; no overwrite')
    old_records=verify_old();rows=load_selection()
    require(len(old_records)==88 and len({(r['file'],r['variant']) for r in old_records})==88,
            'V2 realization set differs')
    require(file_sha256(GT_AUDIT)=='2a7a4f2b050c951f7fcf987ab2cc4af3e33ab2e0d032947c8e9edae0ed209fae',
            'Prior GT-QC changed')
    gt_meta=json.loads(GT_AUDIT.read_text(encoding='utf-8'))
    require(gt_meta['candidate_status']=='BLOCKED_GT_REVIEW' and gt_meta['training_approved'] is False,
            'GT review status must stay blocked; this is diagnostic QC only')
    review_integrity=json.loads((GT_REVIEW/'integrity.json').read_text(encoding='utf-8'))
    require(all(file_sha256(GT_REVIEW/n)==h for n,h in review_integrity['review_sha256'].items()),
            'GT visual evidence changed')
    meta_path=FOV_AUDIT/'AUDIT_ONLY.json'
    require(file_sha256(meta_path)=='050c555e9b4b621e6877a3e0cbe9eb9c801c6bddf06192944a15fc4e62b8c897',
            'Fixed RGB audit changed')
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    require(file_sha256(FOV_AUDIT/'records.json')==meta['output_sha256']['records.json'],'Fixed records changed')
    fov_refs={r['file']:r for r in json.loads((FOV_AUDIT/'records.json').read_text(encoding='utf-8'))}
    before=source_snapshot(rows,__file__)
    extra_paths=[Path(photo.__file__),Path(candidate.__file__),photo.SOURCE,candidate.SOURCE,
        Path(__file__).with_name('test_photometric_candidate.py'),Path(__file__).with_name('prepare_train16.py'),
        OLD/'QC_ONLY.json',meta_path,FOV_AUDIT/'records.json',GT_AUDIT,GT_REVIEW/'integrity.json',GT_REVIEW/'REVIEW.md']
    extra={str(p):file_sha256(p) for p in extra_paths}
    samples={}
    for row in rows:
        name=row['file'];bgr,native_gt,info=read_pair(row)
        raw=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
        mask,alpha,fov=candidate.estimate_candidate(raw);candidate.require_screened(fov)
        ref=fov_refs[name]
        require(fov==ref['fov_trace'] and array_hash(raw)==ref['source_rgb512_sha256'],
                'QC FOV/grid differs from fixed fit480 audit')
        gt=cv2.resize(native_gt,(512,512),interpolation=cv2.INTER_NEAREST)
        require(np.array_equal(raw,load_rgb(OLD/f'images/{Path(name).stem}_raw512.png')),
                'Original RGB differs from V2 comparison')
        same=[r for r in old_records if r['file']==name]
        require(len(same)==(10 if name in ('99_A.png','222_D.png','353_G.png','404_G.png') else 4),
                'Per-image realization count differs')
        reference=same[0]
        require(all(r['roi_xywh_512']==reference['roi_xywh_512'] and
                    r['roi_xywh_native']==reference['roi_xywh_native'] and
                    r['mask_before_sha256']==array_hash(gt) and not r['hard_error'] for r in same),
                'V2 ROI/GT/error records differ')
        samples[name]=(raw,gt,mask,alpha,fov,info,reference['roi_xywh_512'])
    out=begin_output(OUT);write_json(out/'selection.json',rows)
    write_json(out/'recipe.json',dict(version=photo.VERSION,photometry=photo.load_photometry().RECIPE,
        candidate_FOV_version=candidate.VERSION,FOV_source_sha256=candidate.SOURCE_SHA,
        transition='same inward 8px smoothstep',training_approved=False,
        note='Exact88 old V2 realizations replayed. Sampled parameters/RNG unchanged; FOV-core contrast means may change.'))
    records,entries=[],[]
    for name,(raw,gt,mask,alpha,fov,info,rois) in samples.items():
        stem=Path(name).stem
        save_png(out/f'images/{stem}_raw512.png',raw);save_png(out/f'images/{stem}_GT512.png',gt)
        save_png(out/f'images/{stem}_FOV.png',mask.astype(np.uint8)*255)
        overlay=contour_overlay(raw,gt)
        edge=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        overlay[edge]=(255,255,0)
        relative=f'boards/{stem}_FOV.png'
        panels=[(raw,'Original RGB','Exact V2 input'),(mask.astype(np.uint8)*255,'Fixed new FOV','No GT input; reviewed candidate'),
                ((alpha*255).astype(np.uint8),'Unchanged 8px alpha','Diagnostic preview only'),
                (overlay,'FOV + offline GT','GT not used in photometry'),
                (zoom(overlay,rois['edge']),'Same saved edge ROI','Check outer retinal boundary'),
                (zoom(overlay,rois['dark']),'Same saved dark ROI','Check 353_G / 222_D / 404_G')]
        with (out/relative).open('xb') as stream:board(panels,f'{name} | FIXED FOV / QC ONLY').save(stream,format='PNG',compress_level=3)
        entries.append((f'FOV — {name}',relative,'Fixed candidate; GT limitation report retained. Training blocked.'))
    for index,old in enumerate(old_records,1):
        name=old['file'];stem=Path(name).stem;group=old['group'];variant=old['variant'].split('/',1)[1]
        raw,gt,mask,alpha,fov,info,rois=samples[name]
        raw_before,gt_before=array_hash(raw),array_hash(gt)
        old_rgb=load_rgb(OLD/f'images/{stem}_{group}_{variant}.png')
        require(array_hash(old_rgb)==old['result_sha256'],'Bound V2 pixels changed')
        legacy=photo.load_photometry();rng=legacy.restore_rng(old['trace']['rng_before'])
        # Authenticate reproduction of the original before applying the FOV-only candidate.
        replay,replay_trace=legacy.augment_v2(raw,generator=legacy.restore_rng(old['trace']['rng_before']),
            gate_override=old['trace']['gate_override'],stress=old['trace']['stress'],diagnostic_preview=True)
        require(np.array_equal(replay,old_rgb) and replay_trace==old['trace'],
                'Old V2 replay differs; no silent parameter/RNG rematching')
        result,trace=photo.augment_candidate(raw,generator=rng,gate_override=old['trace']['gate_override'],
                                            stress=old['trace']['stress'],qc_preview=True)
        require(photo.sampled_trace(trace)==photo.sampled_trace(old['trace']),
                'Random gate/selection/order/parameters/RNG changed')
        require(trace['fov']['mask_sha256']==fov['mask_sha256'] and trace['fov']['alpha_sha256']==fov['alpha_sha256'],
                'Photometry used a different FOV/alpha')
        outside_changed=int(np.any(result!=raw,axis=2)[~mask].sum())
        require(outside_changed==0 and array_hash(raw)==raw_before and array_hash(gt)==gt_before,
                'Outside-FOV RGB or source/GT mutated')
        image_path=f'images/{stem}_{group}_{variant}.png';save_png(out/image_path,result)
        panels=[(raw,'Original RGB','Same source / no modification'),(old_rgb,'Preserved V2 result','Replayed pixel-exact from recorded RNG'),
                (result,'V2 + FOV V3 candidate','Only FOV changed; not approved training')]
        for key in ('fine','edge','dark'):
            panels.extend([(zoom(raw,rois[key]),f'{key}: original','Exact saved ROI'),
                           (zoom(old_rgb,rois[key]),f'{key}: old V2','Unchanged comparison'),
                           (zoom(result,rois[key]),f'{key}: new FOV','Check vessels / halo / noise / color')])
        panels.extend([(contour_overlay(raw,gt),'Original + GT','Unchanged GT'),
                       (contour_overlay(old_rgb,gt),'Old V2 + GT','Offline display only'),
                       (contour_overlay(result,gt),'New FOV + GT','GT preservation alone is not QC success')])
        relative=f'boards/{stem}_{group}_{variant}.png'
        with (out/relative).open('xb') as stream:
            board(panels,f'{name} | {old["variant"]} | SAME V2 DRAW / FOV-ONLY QC').save(stream,format='PNG',compress_level=3)
        record=dict(file=name,variant=old['variant'],group=group,seed=old['seed'],trace=trace,
            matched_to_V2_record=True,old_V2_replay_pixel_exact=True,sampled_parameters_and_RNG_identical=True,
            original_V1_matching_scope=old['matching_scope'],V1_open_gate_no_operation=old['v1_open_gate_no_operation'],
            outside_FOV_changed_pixels=outside_changed,outside_FOV_exact=True,
            mask_before_sha256=gt_before,mask_after_sha256=array_hash(gt),
            roi_xywh_512=rois,roi_xywh_native=old['roi_xywh_native'],
            result_sha256=array_hash(result),old_V2_result_sha256=old['result_sha256'],
            changed=not np.array_equal(result,raw),pixels_differ_from_old_V2=int(np.any(result!=old_rgb,axis=2).sum()),
            image=image_path,board=relative,GT_used_for_FOV_or_augmentation=False,training_approved=False,
            contrast_FOV_mean_note='Derived mean can change with FOV; random intensity ranges/values unchanged')
        records.append(record)
        note='Forced stress; NOT normal training distribution' if group=='stress' else 'Exact recorded V2 draw; no fresh/reselected random examples'
        entries.append((f'{name} — {old["variant"]}',relative,note))
        if index%8==0 or index==88:print(f'E FOV PHOTOMETRIC QC {index}/88 | exact V2 draw replay; outside-FOV changes=0',flush=True)
    require(source_snapshot(rows,__file__)==before and all(file_sha256(Path(p))==h for p,h in extra.items()),
            'QC source/evidence changed')
    verify_old()
    groups={g:dict(n=sum(r['group']==g for r in records),active=sum(r['trace']['active'] for r in records if r['group']==g),
                   changed=sum(r['changed'] for r in records if r['group']==g)) for g in ('matched','stress','independent')}
    require(groups['matched']['n']==48 and groups['matched']['active']==25 and
            groups['stress']['n']==24 and groups['independent']['n']==16,'QC group counts changed')
    write_page(out,'E_v2 unchanged photometry / new FOV-only QC',
        '48 matched +24 stress +16 independent V2 draws replayed exactly; no reselection. '
        'Same operations/order/sampled parameters and full RNG states; contrast FOV-core mean may differ. '
        'No training or test. Original GT-QC remains BLOCKED_GT_REVIEW. '
        'Geometry alone is not anatomy; inspect halo, background, fine vessels and low-quality images.',entries)
    finish_output(out,records,dict(version=photo.VERSION,created_utc=datetime.now(timezone.utc).isoformat(),
        n_source_pairs=16,n_variants=88,groups=groups,source_snapshot=before,extra_source_sha256=extra,
        all_old_V2_replays_pixel_exact=True,all_sampled_parameters_and_RNG_identical=True,
        all_masks_unchanged=True,all_outside_FOV_RGB_exact=True,GT_QC_status_preserved='BLOCKED_GT_REVIEW',
        candidate_status='REVIEW_REQUIRED',training_approved=False,training_integration=False,
        matching_scope='Exact old V2 draws. V1 linkage remains image+gate only. Independent group replays old V2 independent draws.'),
        ['halo_edge','outside_FOV_artifact','fine_vessel_visibility','noise_contrast_color','GT_alignment','combined_severity'])
    print(json.dumps(groups,indent=2),flush=True)
    print(f'E PHOTOMETRIC QC READY: {out/"index.html"}; REVIEW REQUIRED; training remains blocked.',flush=True)


if __name__=='__main__':
    try:
        argparse.ArgumentParser(description=__doc__).parse_args();run()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

"""Offline GT diagnostics for the already fixed E512 masks; never refit a FOV."""
import argparse
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import audit_train480 as rgb_audit

ROOT=rgb_audit.ROOT
from audit_d_fov_train480_gt import read_gt
from utils.split_manifest import file_sha256, require

AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1'
GT_ROOT=ROOT/'data/FIVES/train/Ground truth'
OUT=ROOT/'artifacts/qc/E_fov_v3_train480_gt_audit_v1'
EXPECTED_AUDIT_SHA='050c555e9b4b621e6877a3e0cbe9eb9c801c6bddf06192944a15fc4e62b8c897'


def read_fixed_mask(ref, folder=AUDIT):
    path=folder/ref['mask']
    require(path.resolve().is_relative_to((folder/'masks').resolve()) and not path.is_symlink(),
            'Redirected fixed FOV mask')
    require(file_sha256(path)==ref['mask_png_sha256'],'Fixed FOV PNG hash changed; no regeneration')
    with Image.open(path) as im:
        values=np.asarray(im)
    require(values.shape==(512,512) and values.dtype==np.uint8 and
            set(np.unique(values)).issubset({0,255}),'Invalid fixed FOV PNG')
    mask=values>127
    require(mask.any() and rgb_audit.array_hash(mask)==ref['fov_trace']['mask_sha256'] and
            ref['fov_trace']['screening_pass'] is True and ref['fov_trace']['geometry_pass'] is True,
            'Fixed bool FOV hash/geometry mismatch; no repair')
    return mask


def pair(row,ref):
    rgb,source=rgb_audit.read_source(row)
    require(source==ref['source_rgb_file'] and rgb_audit.array_hash(rgb)==ref['source_rgb512_sha256'],
            'Recorded RGB source/grid changed')
    fov=read_fixed_mask(ref)  # Must pass BEFORE any GT reading.
    name=row['file'];path=GT_ROOT/name
    require(Path(name).name==name and '/' not in name and '\\' not in name and
            not path.is_symlink() and path.resolve().is_relative_to(GT_ROOT.resolve()),'Unsafe GT source')
    with Image.open(rgb_audit.IMAGE_ROOT/name) as im:
        native_shape=(im.height,im.width)
    stat=path.stat()
    native,info=read_gt(path,row['mask_sha256'],native_shape)
    gt=cv2.resize(native,(512,512),interpolation=cv2.INTER_NEAREST)
    require(file_sha256(path)==row['mask_sha256'] and
            (path.stat().st_size,path.stat().st_mtime_ns)==(stat.st_size,stat.st_mtime_ns),
            'GT source changed during read')
    return rgb,fov,gt,info,dict(sha256=row['mask_sha256'],bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)


def diagnostics(mask,gt):
    require(isinstance(mask,np.ndarray) and mask.shape==(512,512) and mask.dtype==bool and mask.any(),
            'Invalid fixed 512 FOV')
    require(isinstance(gt,np.ndarray) and gt.shape==mask.shape and gt.dtype==np.uint8 and
            set(np.unique(gt)).issubset({0,255}),'Invalid aligned binary GT')
    vessel=gt>127;outside=vessel&~mask
    # Distance to actual FOV support; no artificial zero border at the image frame.
    distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    deep=outside&(distance>2.)
    frame=np.zeros(mask.shape,bool);frame[[0,-1],:]=True;frame[:,[0,-1]]=True
    total=int(vessel.sum());count=int(outside.sum())
    return dict(gt_pixels=total,outside_pixels=count,outside_fraction=count/total if total else 0.,
        outside_more_than_2px512=int(deep.sum()),max_outside_distance_px512=float(distance[outside].max()) if count else 0.,
        outside_on_outer_frame=int((outside&frame).sum()),outside_away_from_outer_frame=int((outside&~frame).sum()),
        deep_on_outer_frame=int((deep&frame).sum()),deep_away_from_outer_frame=int((deep&~frame).sum()),
        gt_on_outer_frame=int((vessel&frame).sum()),frame_definition='outermost row/column only; diagnostic, no crop/exclusion')


def save_board(out,name,rgb,fov,gt,metrics):
    outside=(gt>127)&~fov
    overlay=rgb.copy()
    contours,_=cv2.findContours((gt>127).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contours,-1,(255,0,255),1)
    edges=cv2.morphologyEx(fov.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
    overlay[edges]=(255,255,0);overlay[outside]=(255,40,40)
    distance=cv2.distanceTransform((~fov).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    y,x=np.unravel_index(np.argmax(np.where(outside,distance,-1)),gt.shape) if outside.any() else (256,256)
    left,top=int(np.clip(x-32,0,448)),int(np.clip(y-32,0,448))
    fullgt=np.repeat(gt[...,None],3,axis=2)
    panels=[rgb,overlay,fullgt]+[cv2.resize(v[top:top+64,left:left+64],(512,512),interpolation=cv2.INTER_NEAREST)
                                for v in (rgb,overlay,fullgt)]
    canvas=Image.new('RGB',(1536,1104),(12,15,22));draw=ImageDraw.Draw(canvas);font=ImageFont.load_default(size=15)
    titles=[f'{name} | unchanged RGB',f'GT magenta / FOV yellow / outside red ({metrics["outside_pixels"]})','Unchanged GT / 512 nearest',
            f'Original ROI x{left},y{top},64x64','Same ROI / offline FOV+GT','Same ROI / unchanged GT']
    for index,(panel,title) in enumerate(zip(panels,titles)):
        x,y=(index%3)*512,(index//3)*552;canvas.paste(Image.fromarray(panel),(x,y+40))
        draw.text((x+3,y+6),title,font=font,fill='white')
    relative=f'boards/{Path(name).stem}.png'
    with (out/relative).open('xb') as stream:canvas.save(stream,format='PNG',compress_level=3)
    return relative,[left,top,64,64]


def run(out_path):
    rows=rgb_audit.load_partition()
    require(len(rows)==480 and not (AUDIT/'INCOMPLETE.txt').exists(),'Frozen RGB audit incomplete')
    meta_path=AUDIT/'AUDIT_ONLY.json'
    require(file_sha256(meta_path)==EXPECTED_AUDIT_SHA,'Fixed RGB audit manifest changed')
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    require(meta['screening_pass']==480 and not meta['blocked_files'],'RGB screening did not pass')
    refs=json.loads((AUDIT/'records.json').read_text(encoding='utf-8'))
    require(file_sha256(AUDIT/'records.json')==meta['output_sha256']['records.json'] and
            [r['file'] for r in refs]==[r['file'] for r in rows],'Frozen order/RGB records changed')
    require(all(file_sha256(Path(p))==h for p,h in meta['source_sha256'].items()),'RGB audit source changed')
    snapshot=dict(meta['source_sha256'])
    for path in (meta_path,AUDIT/'records.json',Path(__file__),Path(__file__).with_name('test_gt_train480.py'),
                 ROOT/'scripts/audit_d_fov_train480_gt.py'):
        snapshot[str(path)]=file_sha256(path)
    # Authenticate every fixed mask first. Never call a FOV detector in this stage.
    for ref in refs:read_fixed_mask(ref)
    fit16_path=rgb_audit.REFERENCE/'records.json'
    fit16={r['file']:r for r in json.loads(fit16_path.read_text(encoding='utf-8'))}
    out=rgb_audit.claim_output(out_path);records=[]
    print('Offline GT QC: all480 fixed FOV hashes verified BEFORE GT; no detector/refitting/models.',flush=True)
    with (out/'records.jsonl').open('x',encoding='utf-8') as journal:
        for index,(row,ref) in enumerate(zip(rows,refs),1):
            rgb,fov,gt,info,source=pair(row,ref)
            before,mask_before=rgb_audit.array_hash(gt),rgb_audit.array_hash(fov)
            metrics=diagnostics(fov,gt)
            if row['file'] in fit16:
                prior=fit16[row['file']]
                require(before==prior['mask_before_sha256'] and
                        metrics['outside_pixels']==prior['candidate_GT']['outside_FOV'],
                        'Prior fit16 GT/grid containment differs; no rematching')
            record=dict(file=row['file'],source_GT=source,source_RGB=ref['source_rgb_file'],GT_source_info=info,
                fov_mask_sha256=mask_before,fov_PNG_sha256=ref['mask_png_sha256'],
                GT_before_sha256=before,GT_after_sha256=rgb_audit.array_hash(gt),containment=metrics,
                FOV_fixed_before_GT=True,GT_used_for_detection=False,training_approved=False)
            if metrics['outside_pixels'] or row['file'] in ('353_G.png','222_D.png','404_G.png','373_G.png'):
                record['board'],record['ROI_xywh_512']=save_board(out,row['file'],rgb,fov,gt,metrics)
            require(rgb_audit.array_hash(fov)==mask_before and rgb_audit.array_hash(gt)==before,'QC changed FOV or GT')
            records.append(record);journal.write(json.dumps(record,allow_nan=False)+'\n');journal.flush()
            if index%40==0:
                print(f'E GT QC {index}/480 | images outside={sum(r["containment"]["outside_pixels"]>0 for r in records)} '
                      f'| deep={sum(r["containment"]["outside_more_than_2px512"]>0 for r in records)}',flush=True)
    require(all(file_sha256(Path(p))==h for p,h in snapshot.items()),'QC code/reference changed')
    for r,ref in zip(records,refs):
        path=GT_ROOT/r['file'];stat=path.stat();expected=r['source_GT']
        require(file_sha256(path)==expected['sha256'] and (stat.st_size,stat.st_mtime_ns)==
                (expected['bytes'],expected['mtime_ns']),'Original GT changed')
        require(file_sha256(rgb_audit.IMAGE_ROOT/r['file'])==ref['source_rgb_file']['sha256'],'RGB changed')
        read_fixed_mask(ref)
    deep=[r['file'] for r in records if r['containment']['outside_more_than_2px512']]
    total_keys=('gt_pixels','outside_pixels','outside_more_than_2px512','outside_on_outer_frame',
                'outside_away_from_outer_frame','deep_on_outer_frame','deep_away_from_outer_frame')
    totals={key:sum(r['containment'][key] for r in records) for key in total_keys}
    rgb_audit.write_new(out/'records.json',records)
    with (out/'containment.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        fields=['file',*records[0]['containment'].keys()];writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows(dict(file=r['file'],**r['containment']) for r in records)
    page=('<!doctype html><meta charset="utf-8"><title>E fit480 offline GT containment</title>'
          '<style>body{background:#111722;color:#edf3fb;font:17px system-ui;margin:24px}a{color:#9cd3ff}img{max-width:100%}</style>'
          '<h1>E fixed512 FOV / offline GT QC</h1><p>NOT model scores or training approval. '
          'No GT cleanup, FOV change, frame crop or sample removal. Red=GT outside FOV.</p>'
          '<p><a href="records.json">Records</a> · <a href="containment.csv">CSV</a></p>')
    for r in sorted(records,key=lambda r:-r['containment']['outside_more_than_2px512']):
        if 'board' in r:
            page+=f'<h2>{html.escape(r["file"])}</h2><p>{html.escape(str(r["containment"]))}</p><img loading="lazy" src="{r["board"]}">'
    with (out/'index.html').open('x',encoding='utf-8') as stream:stream.write(page+'</html>')
    summary=dict(version='E_FOV_TRAIN480_GT_QC_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        generation_status='complete',n_pairs=480,input_grid='original RGB/GT -> INTER_NEAREST 512',
        fixed_RGB_audit_sha256=EXPECTED_AUDIT_SHA,all_fixed_FOV_hashes_match=True,
        source_sha256=snapshot,all_original_GT_hashes_sizes_mtimes_unchanged=True,
        candidate_status='BLOCKED_GT_REVIEW' if deep else 'REVIEW_REQUIRED',training_approved=False,
        deep_review_files=deep,images_with_outside=sum(r['containment']['outside_pixels']>0 for r in records),
        totals=totals,GT_used_for_detection=False,validation_or_test_read=False,augmentation_applied=False,
        note='2px/outer frame are spatial diagnostics; no tolerance-based repair or exclusion',
        output_sha256={p.relative_to(out).as_posix():file_sha256(p) for p in sorted(out.rglob('*'))
                       if p.is_file() and p.name!='INCOMPLETE.txt'})
    rgb_audit.write_new(out/'GT_QC_ONLY.json',summary);(out/'INCOMPLETE.txt').unlink()
    print(json.dumps({k:summary[k] for k in ('n_pairs','candidate_status','images_with_outside','totals','deep_review_files')},indent=2),flush=True)
    print(f'E GT QC COMPLETE: {out/"index.html"}; no augmentation or training release.',flush=True)
    require(not deep,'BLOCKED_GT_REVIEW: inspect fixed-mask containment; no silent acceptance')


if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
        run(parser.parse_args().out)
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

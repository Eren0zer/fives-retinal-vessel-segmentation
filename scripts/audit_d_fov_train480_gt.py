"""Offline GT containment QC of hash-verified V3 masks. No learning/preprocessing."""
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

from audit_d_fov_train480 import (ROOT, SPEC, VERSION, SPLIT_HASH, MANIFEST,
    file_sha256, require, digest_array, dump_new, load_partition, source_path,
    reference_snapshot, claim_output)

RGB_AUDIT = ROOT / 'artifacts/qc/D_fov_v3_train480_rgb_audit_v1'
GT_ROOT = ROOT / 'data/FIVES/train/Ground truth'
SENTINELS = {'102_A.png', '326_G.png', '373_G.png', '122_A.png', '353_G.png'}


def replay_mask(rgb, trace):
    """Replay only recorded RGB operations; equality to the old native hash is mandatory.

    This is not a new detector or a GT-based repair. Any mismatch fails without
    rerunning RANSAC, switching methods or modifying the recorded mask.
    """
    require(trace.get('version') == VERSION and trace.get('parameters') == SPEC and
            trace.get('geometry_pass') is True, 'Unverified V3 trace')
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3 and
            rgb.shape[2] == 3 and rgb.shape[0] == rgb.shape[1], 'Invalid RGB replay input')
    require(digest_array(rgb) == trace['source_rgb_sha256'], 'Decoded RGB hash changed')
    center, radius = trace['center_xy_native'], trace['radius_native']
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    circle = (xx-center[0])**2+(yy-center[1])**2 <= radius**2
    require(digest_array(circle) == trace['circle_mask_sha256'], 'Circle replay hash mismatch')
    background = np.asarray(trace['background_rgb'], dtype=np.float32)
    excess = (rgb.astype(np.float32)-background).max(axis=2)
    seed = (cv2.medianBlur(excess, SPEC['median_kernel']) > trace['excess_threshold']).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    require(n > 1, 'No native RGB component during replay')
    observed = labels == (1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    mask = circle | observed
    require(digest_array(mask) == trace['mask_sha256'], 'Native FOV replay hash mismatch; no repair')
    return mask


def gt_path(name):
    require(Path(name).name == name and '/' not in name and '\\' not in name, 'Unsafe GT filename')
    path = GT_ROOT / name
    require(not path.is_symlink() and path.resolve().is_relative_to(GT_ROOT.resolve()), 'Redirected GT')
    return path


def read_gt(path, expected_hash, shape):
    require(file_sha256(path) == expected_hash, f'Frozen GT hash changed: {path.name}')
    with Image.open(path) as im:
        info = dict(mode=im.mode)
        if 'A' in im.getbands():
            alpha = np.asarray(im.getchannel('A'))
            info.update(alpha_min=int(alpha.min()), alpha_max=int(alpha.max()))
            require(np.all(alpha == 255), 'Nonopaque GT alpha; no silent conversion')
    gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    require(gt is not None and gt.dtype == np.uint8 and gt.shape == shape and
            set(np.unique(gt)).issubset({0,255}), 'Invalid binary/aligned GT')
    return gt, info


def containment(fov, gt):
    require(isinstance(fov, np.ndarray) and fov.dtype == bool and fov.ndim == 2 and
            fov.shape[0] == fov.shape[1] and fov.any(), 'Invalid/empty FOV for GT QC')
    require(isinstance(gt, np.ndarray) and gt.dtype == np.uint8 and gt.shape == fov.shape and
            set(np.unique(gt)).issubset({0,255}), 'Invalid GT for containment QC')
    outside = (gt > 127) & ~fov
    distances = cv2.distanceTransform((~fov).astype(np.uint8), cv2.DIST_L2, 5)
    values = distances[outside].astype(np.float64)*(512.0/gt.shape[0])
    return dict(gt_pixels=int((gt > 127).sum()), outside_pixels=int(outside.sum()),
        outside_fraction=float(outside.sum()/max(1,int((gt > 127).sum()))),
        outside_more_than_2px512=int((values > 2.0).sum()),
        max_outside_distance_px512=float(values.max()) if len(values) else 0.)


def both_grids(fov, gt):
    native = containment(fov, gt)
    model_fov = cv2.resize(fov.astype(np.uint8), (512,512), interpolation=cv2.INTER_NEAREST).astype(bool)
    model_gt = cv2.resize(gt, (512,512), interpolation=cv2.INTER_NEAREST)
    return dict(native=native, model512=containment(model_fov, model_gt))


def load_reference(rows):
    require(not (RGB_AUDIT/'INCOMPLETE.txt').exists(), 'RGB audit is incomplete')
    meta_path = RGB_AUDIT/'AUDIT_ONLY.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    require(meta.get('version') == 'D_FOV_TRAIN480_RGB_AUDIT_v1' and
            meta.get('generation_status') == 'complete' and meta.get('n_images') == 480 and
            meta.get('geometry_blocked') == 0 and meta.get('detector_spec') == SPEC and
            meta.get('split_sha256') == SPLIT_HASH, 'Unverified RGB audit')
    detector = ROOT/'scripts/fov_ransac_candidate_v3.py'
    require(meta['source_sha256'].get(str(detector)) == file_sha256(detector), 'V3 detector changed')
    path = RGB_AUDIT/'records.json'
    require(file_sha256(path) == meta['output_sha256']['records.json'], 'RGB audit records changed')
    records = json.loads(path.read_text(encoding='utf-8'))
    require([r['file'] for r in records] == [r['file'] for r in rows], 'Frozen train480 order differs')
    for r, row in zip(records, rows):
        require(r['source_image_sha256'] == row['image_sha256'] and
                r['fov_trace'].get('geometry_pass') is True, 'Unverified RGB member')
    snapshot = reference_snapshot()
    paths = [meta_path, path, Path(__file__), ROOT/'tests/test_d_fov_train480_gt.py',
             ROOT/'D_FOV_TRAIN480_GT_QC_NOTLARI.md']
    snapshot.update({str(p):file_sha256(p) for p in paths})
    return records, snapshot


def save_board(out, name, rgb, fov, gt, metrics):
    outside = (gt > 127) & ~fov
    overlay = rgb.copy()
    contours, _ = cv2.findContours((gt > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255,0,255), 1)
    edge = cv2.morphologyEx(fov.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8)) > 0
    overlay[edge] = (255,255,0)
    overlay[outside] = (255,40,40)
    h,w = gt.shape
    if outside.any():
        distance = cv2.distanceTransform((~fov).astype(np.uint8),cv2.DIST_L2,5)
        y,x = np.unravel_index(np.argmax(np.where(outside,distance,-1)),gt.shape)
    else:
        x,y = w//2,h//2
    side=min(384,h,w);x0=int(np.clip(x-side//2,0,w-side));y0=int(np.clip(y-side//2,0,h-side))
    roi=(x0,y0,side,side)
    fullgt=np.repeat(gt[...,None],3,axis=2)
    panels=[cv2.resize(im,(512,512),interpolation=cv2.INTER_NEAREST) for im in (rgb,overlay,fullgt)]
    panels += [im[y0:y0+side,x0:x0+side] for im in (rgb,overlay,fullgt)]
    canvas=Image.new('RGB',(1536,2*552),(12,15,22));draw=ImageDraw.Draw(canvas);font=ImageFont.load_default(size=17)
    titles=['Original RGB','GT=magenta / FOV=yellow / outside=red','Unchanged GT',
            'Native ROI: original','Native ROI: offline GT/FOV','Native ROI: unchanged GT']
    for i,(panel,title) in enumerate(zip(panels,titles)):
        x,y=(i%3)*512,(i//3)*552
        canvas.paste(Image.fromarray(panel),(x,y+40));draw.text((x+4,y+6),title,font=font,fill='white')
    relative='boards/'+Path(name).stem+'.png'
    with (out/relative).open('xb') as stream:canvas.save(stream,format='PNG',compress_level=3)
    return relative, list(roi)


def finish(out, records, snapshot):
    grids={}
    for grid in ('native','model512'):
        values=[r['containment'][grid] for r in records]
        grids[grid]=dict(images_with_outside=sum(v['outside_pixels'] > 0 for v in values),
            images_with_deep_outside=sum(v['outside_more_than_2px512'] > 0 for v in values),
            total_gt_pixels=sum(v['gt_pixels'] for v in values),
            total_outside_pixels=sum(v['outside_pixels'] for v in values),
            total_deep_outside_pixels=sum(v['outside_more_than_2px512'] for v in values),
            maximum_image_outside_fraction=max(v['outside_fraction'] for v in values),
            maximum_outside_distance_px512=max(v['max_outside_distance_px512'] for v in values))
    deep=any(g['images_with_deep_outside'] for g in grids.values())
    summary=dict(version='D_FOV_TRAIN480_GT_QC_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        generation_status='complete',n_pairs=len(records),mask_replay_hashes_match=True,
        grids=grids,source_sha256=snapshot,approved_for_training=False,
        candidate_status='BLOCKED_GT_REVIEW' if deep else 'REVIEW_REQUIRED',
        scope='Offline frozen fit480 only; GT read AFTER RGB-only FOV replay/hash verification; no model scores',
        policy='No GT/threshold/membership/mask changes; 2px distance is a spatial review flag, not acceptance of loss')
    dump_new(out/'records.json',records)
    with (out/'containment.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        fields=['file','native_outside','native_deep','native_fraction','model512_outside','model512_deep','model512_fraction']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in records:
            a,b=r['containment']['native'],r['containment']['model512']
            writer.writerow(dict(file=r['file'],native_outside=a['outside_pixels'],native_deep=a['outside_more_than_2px512'],
                native_fraction=a['outside_fraction'],model512_outside=b['outside_pixels'],
                model512_deep=b['outside_more_than_2px512'],model512_fraction=b['outside_fraction']))
    page=('<!doctype html><meta charset="utf-8"><title>D V3 fit480 offline GT QC</title>'
          '<style>body{background:#111722;color:#edf3fb;font:17px system-ui;margin:24px}a{color:#9cd3ff}img{max-width:100%}</style>'
          '<h1>D V3 — offline train480 GT containment</h1><p>Not a model metric or training approval. '
          'FOV is replayed from the earlier RGB audit and hash verified BEFORE GT is read. '
          'GT and source images are never altered. Red=outside GT; yellow=estimated FOV; magenta=GT.</p>'
          '<p><a href="records.json">All 480 records</a> · <a href="containment.csv">CSV</a></p>')
    for r in sorted(records,key=lambda r:(-r['containment']['model512']['outside_more_than_2px512'],
                    -r['containment']['native']['outside_more_than_2px512'],-r['containment']['native']['outside_pixels'])):
        if 'board' not in r:continue
        a,b=r['containment']['native'],r['containment']['model512']
        page+=(f'<section><h2>{html.escape(r["file"])}</h2><p>Outside native={a["outside_pixels"]}, '
            f'512={b["outside_pixels"]}; deep native={a["outside_more_than_2px512"]}, '
            f'512={b["outside_more_than_2px512"]}. Offline QC only.</p><img loading="lazy" src="{r["board"]}"></section>')
    with (out/'index.html').open('x',encoding='utf-8') as stream:stream.write(page)
    summary['output_sha256']={p.relative_to(out).as_posix():file_sha256(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name != 'INCOMPLETE.txt'}
    dump_new(out/'GT_QC_ONLY.json',summary);(out/'INCOMPLETE.txt').unlink()
    return summary


def run(out_path):
    rows=load_partition();refs,snapshot=load_reference(rows)
    out=claim_output(out_path);records=[]
    print('OFFLINE GT QC: frozen fit480; replaying RGB-only FOV masks before reading GT.',flush=True)
    with (out/'records.jsonl').open('x',encoding='utf-8') as stream:
        for i,(row,ref) in enumerate(zip(rows,refs),1):
            ip=source_path(row['file']);mp=gt_path(row['file'])
            require(file_sha256(ip)==row['image_sha256'],'Frozen RGB file changed')
            rgb=cv2.cvtColor(cv2.imread(str(ip),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            fov=replay_mask(rgb,ref['fov_trace'])  # Mandatory before ANY GT decoding.
            gt,info=read_gt(mp,row['mask_sha256'],fov.shape)
            before=digest_array(gt);metrics=both_grids(fov,gt)
            record=dict(file=row['file'],source_image_sha256=row['image_sha256'],source_gt_sha256=row['mask_sha256'],
                fov_mask_sha256=digest_array(fov),fov_matches_rgb_audit=True,GT_source=info,
                GT_before_sha256=before,GT_after_sha256=digest_array(gt),containment=metrics,
                approved_for_training=False,GT_used_for_detection=False)
            if any(v['outside_pixels'] for v in metrics.values()) or row['file'] in SENTINELS:
                record['board'],record['roi_xywh_native']=save_board(out,row['file'],rgb,fov,gt,metrics)
            require(digest_array(fov)==ref['fov_trace']['mask_sha256'] and digest_array(gt)==before,'QC mutated FOV/GT')
            records.append(record);stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush()
            if i%40==0 or any(v['outside_more_than_2px512'] for v in metrics.values()):
                print(f'GT QC {i}/480: {row["file"]} | outside native/512='
                    f'{metrics["native"]["outside_pixels"]}/{metrics["model512"]["outside_pixels"]} | deep='
                    f'{metrics["native"]["outside_more_than_2px512"]}/{metrics["model512"]["outside_more_than_2px512"]}',flush=True)
    require(all(file_sha256(Path(p))==h for p,h in snapshot.items()),'QC source changed')
    for row in rows:
        require(file_sha256(source_path(row['file']))==row['image_sha256'] and
                file_sha256(gt_path(row['file']))==row['mask_sha256'],'Frozen RGB/GT changed during QC')
    summary=finish(out,records,snapshot)
    print(json.dumps({k:summary[k] for k in ('n_pairs','grids','candidate_status','approved_for_training')},indent=2),flush=True)
    print(f'Open: {out/"index.html"}\nOFFLINE GT QC COMPLETE; no training/model performance.',flush=True)
    return 1 if summary['candidate_status']=='BLOCKED_GT_REVIEW' else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts/qc/D_fov_v3_train480_gt_audit_v1')
    try:sys.exit(run(parser.parse_args().out))
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

"""Frozen E-grid fit480 RGB FOV audit. No GT, validation/test images or augmentation."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

import candidate

ROOT = candidate.ROOT
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'benchmark'))
from audit_d_fov_train480 import (load_partition, claim_output, inspection_flags, save_board,
                                  REVIEW_RULES, MANIFEST, SPLIT_HASH)
from utils.split_manifest import file_sha256, require

REFERENCE = ROOT/'artifacts/qc/E_fov_v3_train16_v1'
IMAGE_ROOT = ROOT/'data/FIVES/train/Original'
OUT = ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1'
PRIORITY_FLAGS = {'GEOMETRY_BLOCKED', 'RAW_BOUNDARY_INCONSISTENT', 'LARGE_CIRCULAR_COMPLETION'}


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_source(row, root=IMAGE_ROOT):
    name = row['file']
    require(Path(name).name == name and '/' not in name and '\\' not in name, 'Unsafe source filename')
    path = root/name
    require(path.is_file() and not path.is_symlink() and
            not (getattr(path.stat(), 'st_file_attributes', 0) & 0x400) and
            path.resolve().is_relative_to(root.resolve()), 'Missing or redirected fit RGB source')
    before = path.stat()
    require(file_sha256(path) == row['image_sha256'], f'Frozen fit RGB hash changed: {name}')
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.dtype == np.uint8 and bgr.ndim == 3 and bgr.shape[2] == 3,
            f'Unreadable original RGB: {name}')
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_NEAREST)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and
            file_sha256(path) == row['image_sha256'], f'RGB source changed during audit: {name}')
    return rgb, dict(sha256=row['image_sha256'], bytes=after.st_size, mtime_ns=after.st_mtime_ns)


def analyze(rgb):
    before = array_hash(rgb)
    fov, alpha, trace = candidate.estimate_candidate(rgb)
    flags, completion = inspection_flags(fov, trace)
    if not trace['screening_pass'] and 'GEOMETRY_BLOCKED' not in flags:
        flags.append('GEOMETRY_BLOCKED')
    require(array_hash(rgb) == before, 'Detector changed RGB')
    return fov, dict(fov_trace=trace, inspection_flags=flags, completion_fraction=completion,
                    priority_review=bool(PRIORITY_FLAGS.intersection(flags)),
                    source_rgb512_sha256=before, source_rgb_unchanged=True,
                    approved_for_training=False, GT_read=False, augmentation_applied=False)


def reference_snapshot():
    require(not (REFERENCE/'INCOMPLETE.txt').exists(), 'Reference QC incomplete')
    meta_path = REFERENCE/'QC_ONLY.json'
    require(file_sha256(meta_path) == '535a17dd60fc30b4f9b2405735f81282a26322f9aee0f76c4a0ba9cc8e80dc9e',
            'Reviewed E fit16 QC manifest changed')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    require(meta['generation_status'] == 'complete' and meta['n_source_pairs'] == 16 and
            meta['geometry_pass_count'] == 16 and not meta['hard_errors'] and
            meta['version'] == candidate.VERSION, 'Unexpected E fit16 reference')
    paths = [meta_path, Path(__file__), Path(candidate.__file__), candidate.SOURCE,
             ROOT/'research/e_fov_v3_qc/test_audit_train480.py',
             ROOT/'scripts/audit_d_fov_train480.py', ROOT/'benchmark/utils/split_manifest.py']
    for name in ('records.json', 'selection.json'):
        path = REFERENCE/name
        require(file_sha256(path) == meta['output_sha256'][name], 'E fit16 records/selection changed')
        paths.append(path)
    require(meta['extra_source_sha256'][str(Path(candidate.__file__))] == file_sha256(Path(candidate.__file__))
            and meta['extra_source_sha256'][str(candidate.SOURCE)] == candidate.SOURCE_SHA,
            'E fit480 candidate differs from reviewed fit16 candidate')
    paths += [MANIFEST/name for name in ('split.json', 'dataset_order.csv', 'train.csv', 'val.csv')]
    snapshot = {str(path): file_sha256(path) for path in paths}
    records = json.loads((REFERENCE/'records.json').read_text(encoding='utf-8'))
    require(len(records) == len({r['file'] for r in records}) == 16, 'Invalid fit16 membership')
    # Read reference records only; deliberately do not walk its GT-containing source_snapshot.
    return snapshot, {r['file']: r for r in records}


def run(out_path):
    rows = load_partition()  # Historical split/order/duplicate checks; metadata only.
    require(len(rows) == len({r['file'] for r in rows}) == 480, 'Frozen fit480 membership differs')
    snapshot, references = reference_snapshot()
    require(set(references).issubset({r['file'] for r in rows}), 'Reference fit16 not inside fit480')
    out = claim_output(out_path)
    (out/'masks').mkdir()
    records = []
    print('Frozen split55 fit480 only; RGB -> nearest512. No GT/validation/test images or augmentation.', flush=True)
    with (out/'records.jsonl').open('x', encoding='utf-8') as journal:
        for index, row in enumerate(rows, 1):
            rgb, source = read_source(row)
            fov, record = analyze(rgb)
            name = row['file']
            if name in references:
                ref = references[name]
                require(record['source_rgb512_sha256'] == ref['source_rgb512_sha256'] and
                        record['fov_trace'] == ref['candidate_trace'],
                        f'Fit16/fit480 FOV or trace mismatch: {name}; no rematching')
            relative = f'masks/{Path(name).stem}.png'
            with (out/relative).open('xb') as stream:
                Image.fromarray(fov.astype(np.uint8)*255).save(stream, format='PNG', compress_level=3)
            record.update(file=name, original_index=int(row['original_index']), source_rgb_file=source,
                          mask=relative, mask_png_sha256=file_sha256(out/relative),
                          matches_prior_fit16=name in references)
            save_board(out, name, rgb, fov, record)
            journal.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n');journal.flush()
            records.append(record)
            if index % 40 == 0 or index == 480:
                print(f'E FOV AUDIT {index}/480 | blocked={sum(not r["fov_trace"]["screening_pass"] for r in records)} '
                      f'| priority_review={sum(r["priority_review"] for r in records)}', flush=True)
    require(all(file_sha256(Path(path)) == expected for path, expected in snapshot.items()),
            'Candidate/reference metadata changed during audit')
    for record in records:
        path = IMAGE_ROOT/record['file'];stat = path.stat();expected = record['source_rgb_file']
        require((stat.st_size,stat.st_mtime_ns) == (expected['bytes'],expected['mtime_ns']) and
                file_sha256(path) == expected['sha256'], 'Source image changed during audit')
    blocked = [r['file'] for r in records if not r['fov_trace']['screening_pass']]
    priority = [r['file'] for r in records if r['priority_review']]
    flags = {flag:sum(flag in r['inspection_flags'] for r in records)
             for flag in sorted({f for r in records for f in r['inspection_flags']})}
    write_new(out/'records.json',records)
    with (out/'fov_audit.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        fields=['file','screening_pass','fov_fraction','supported_sectors','boundary_residual_p90_px512',
                'raw_boundary_p90_px512','completion_fraction','priority_review','flags']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in records:
            writer.writerow(dict(file=r['file'],**{k:r['fov_trace'].get(k) for k in fields[1:6]},
                completion_fraction=r['completion_fraction'],priority_review=r['priority_review'],
                flags='; '.join(r['inspection_flags'])))
    page=('<!doctype html><meta charset="utf-8"><title>E fit480 RGB FOV QC</title>'
          '<style>body{background:#111722;color:#edf3fb;font:17px system-ui;margin:24px}'
          'a{color:#9cd3ff}img{max-width:100%}section{border-top:1px solid #68768a}</style>'
          f'<h1>E FOV — fixed 512 grid / fit480</h1><p>Blocked={len(blocked)}; priority={len(priority)}. '
          'RGB-only audit. No GT, val/test images, augmentation or training. '
          'Geometry/area is NOT anatomical validation. Partial angular support and canvas contact '
          'are recorded review context; they never silently authorize training.</p>'
          '<p><a href="fov_audit.csv">CSV</a> · <a href="records.json">Traces</a></p>')
    for r in sorted(records,key=lambda x:(x['file'] not in blocked,not x['priority_review'])):
        page+=(f'<section><h2>{html.escape(r["file"])}</h2><p>{html.escape("; ".join(r["inspection_flags"]))}</p>'
               f'<a href="{r["board"]}"><img loading="lazy" src="{r["board"]}"></a></section>')
    with (out/'index.html').open('x',encoding='utf-8') as stream:stream.write(page+'</html>')
    summary=dict(version='E_FOV_TRAIN480_RGB_AUDIT_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        generation_status='complete',candidate_status='BLOCKED_GEOMETRY' if blocked else 'REVIEW_REQUIRED',
        n_images=480,screening_pass=480-len(blocked),blocked_files=blocked,priority_review_files=priority,
        inspection_flag_counts=flags,inspection_rules=REVIEW_RULES,split_sha256=SPLIT_HASH,
        reference_fit16_matches=sum(r['matches_prior_fit16'] for r in records),source_sha256=snapshot,
        training_approved=False,GT_read=False,validation_or_test_images_read=False,augmentation_applied=False,
        input_grid='original RGB -> INTER_NEAREST 512',candidate_version=candidate.VERSION,
        all_source_hashes_sizes_mtimes_unchanged=True,
        output_sha256={p.relative_to(out).as_posix():file_sha256(p) for p in sorted(out.rglob('*'))
                       if p.is_file() and p.name!='INCOMPLETE.txt'})
    write_new(out/'AUDIT_ONLY.json',summary)
    (out/'INCOMPLETE.txt').unlink()
    print(json.dumps({k:summary[k] for k in ('n_images','screening_pass','blocked_files',
        'priority_review_files','inspection_flag_counts','reference_fit16_matches')},ensure_ascii=False,indent=2),flush=True)
    print(f'E FOV AUDIT COMPLETE: {out/"index.html"}; training remains blocked pending review.',flush=True)
    require(not blocked, 'Geometry failures; no fallback, sample removal or training release')


if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
        run(parser.parse_args().out)
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

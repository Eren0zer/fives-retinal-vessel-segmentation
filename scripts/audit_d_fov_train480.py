"""Fixed V3 RGB-only FOV audit on frozen fit480. No GT, D transform or models."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from utils.split_manifest import file_sha256, read_rows, require, manifest_indices
from fov_ransac_candidate_v3 import VERSION, SPEC, detect_fov

SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
MANIFEST = ROOT / 'data/splits/A_raw_seed23_split55'
IMAGE_ROOT = ROOT / 'data/FIVES/train/Original'
QC_REFERENCE = ROOT / 'artifacts/qc/D_ransac_candidate_train_v3'
REVIEW_RULES = dict(raw_boundary_p90_px512_gt=2.0, supported_sectors_lt=12,
                    completion_fraction_gt=0.05, touches_canvas=True)


def digest_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def dump_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load_partition():
    """Metadata only: shared historical ordering/duplicate checks, no content reads."""
    require(file_sha256(MANIFEST / 'split.json') == SPLIT_HASH, 'Frozen split hash changed')
    order = read_rows(MANIFEST / 'dataset_order.csv')
    names = [r['file'] for r in order]
    train_idx, val_idx = manifest_indices(names, names,
        dict(split_manifest=str(MANIFEST), split_manifest_sha256=SPLIT_HASH, random_seed=55),
        verify_content=False)
    require(len(train_idx) == 480 and len(val_idx) == 120, 'Expected frozen 480/120 partition')
    return [order[i] for i in train_idx]


def source_path(name):
    require(Path(name).name == name and '/' not in name and '\\' not in name, 'Unsafe input filename')
    path = IMAGE_ROOT / name
    require(not path.is_symlink() and path.resolve().is_relative_to(IMAGE_ROOT.resolve()),
            'Redirected source image')
    return path


def reference_snapshot():
    meta_path = QC_REFERENCE / 'QC_ONLY.json'
    require(not (QC_REFERENCE / 'INCOMPLETE.txt').exists(), 'Reference train16 QC is incomplete')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    require(meta.get('version') == 'D_RANSAC_QC_v3' and meta.get('generation_status') == 'complete'
            and meta.get('n_source_pairs') == 16 and not meta.get('hard_errors')
            and meta.get('fov_spec') == SPEC, 'Reference V3 recipe/QC differs')
    detector = ROOT / 'scripts/fov_ransac_candidate_v3.py'
    require(meta['extra_source_sha256'].get(str(detector)) == file_sha256(detector),
            'V3 detector differs from the reviewed train16 candidate')
    paths = [meta_path, detector, Path(__file__), ROOT / 'tests/test_d_fov_train480_audit.py',
             ROOT / 'D_FOV_TRAIN480_TARAMA_NOTLARI.md',
             ROOT / 'benchmark/utils/split_manifest.py']
    paths += [MANIFEST / n for n in ('split.json', 'dataset_order.csv', 'train.csv', 'val.csv')]
    for name in ('records.json', 'selection.json'):
        path = QC_REFERENCE / name
        require(file_sha256(path) == meta['output_sha256'][name], 'Reference V3 records changed')
        paths.append(path)
    # Deliberately do NOT walk reference source_snapshot: it contains GT paths.
    return {str(p): file_sha256(p) for p in paths}


def claim_output(path, allowed=None):
    allowed = (ROOT / 'artifacts/qc' if allowed is None else Path(allowed)).resolve()
    out = Path(path).resolve()
    require(out != allowed and out.is_relative_to(allowed), 'Output must stay below artifacts/qc')
    require(not out.exists(), 'Output exists; no overwrite/reuse')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'INCOMPLETE.txt').write_text('Unfinished RGB audit; NOT approved training data.\n', encoding='utf-8')
    (out / 'boards').mkdir()
    return out


def inspection_flags(fov, trace):
    """Review routing only; never changes detector acceptance, masks or membership."""
    flags = []
    if not trace.get('geometry_pass'):
        flags.append('GEOMETRY_BLOCKED')
    raw_p90 = trace.get('raw_boundary_p90_px512')
    if raw_p90 is not None and raw_p90 > REVIEW_RULES['raw_boundary_p90_px512_gt']:
        flags.append('RAW_BOUNDARY_INCONSISTENT')
    if trace.get('supported_sectors', 0) < REVIEW_RULES['supported_sectors_lt']:
        flags.append('PARTIAL_ANGULAR_SUPPORT')
    final_pixels = int(fov.sum())
    completion = max(0, final_pixels-int(trace.get('observed_rgb_pixels', 0)))
    fraction = completion/max(1, final_pixels)
    if fraction > REVIEW_RULES['completion_fraction_gt']:
        flags.append('LARGE_CIRCULAR_COMPLETION')
    if fov[0].any() or fov[-1].any() or fov[:, 0].any() or fov[:, -1].any():
        flags.append('FOV_TOUCHES_CANVAS')
    return flags, fraction


def analyze_rgb(rgb):
    before = digest_array(rgb)
    fov, trace = detect_fov(rgb)
    require(digest_array(rgb) == before, 'FOV detector mutated RGB source')
    flags, completion = inspection_flags(fov, trace)
    return fov, dict(fov_trace=trace, inspection_flags=flags, completion_fraction=completion,
                     source_rgb_unchanged=True, approved_for_training=False)


def save_board(out, name, rgb, fov, record):
    small = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(fov.astype(np.uint8), (384, 384), interpolation=cv2.INTER_NEAREST)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    overlay = small.copy()
    overlay[edge] = (255, 255, 0)
    panels = [small, overlay, np.repeat((mask*255)[..., None], 3, axis=2)]
    canvas = Image.new('RGB', (1152, 416), (12, 15, 22))
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=16)
    for k, (panel, title) in enumerate(zip(panels, ('Original RGB', 'Yellow: candidate FOV', 'Diagnostic mask'))):
        canvas.paste(Image.fromarray(panel), (k*384, 32))
        draw.text((k*384+4, 5), f'{name} | {title}', font=font, fill='white')
    relative = 'boards/' + Path(name).stem + '.png'
    with (out / relative).open('xb') as stream:
        canvas.save(stream, format='PNG', compress_level=3)
    record['board'] = relative


def finish(out, records, snapshot):
    blocked = sum(not r['fov_trace'].get('geometry_pass') for r in records)
    flagged = sum(bool(r['inspection_flags']) for r in records)
    summary = dict(version='D_FOV_TRAIN480_RGB_AUDIT_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        generation_status='complete', candidate_status='BLOCKED_GEOMETRY' if blocked else 'REVIEW_REQUIRED',
        n_images=len(records), geometry_pass=len(records)-blocked, geometry_blocked=blocked,
        inspection_flagged=flagged, unflagged=len(records)-flagged,
        detector_version=VERSION, detector_spec=SPEC, inspection_rules=REVIEW_RULES,
        split_sha256=SPLIT_HASH, source_sha256=snapshot, approved_for_training=False,
        scope='Only frozen fit480 RGB; no GT masks or val/test images read; no D transforms/models',
        runtime=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__))
    dump_new(out / 'records.json', records)
    fields = ['file', 'geometry_pass', 'fov_fraction', 'circle_fraction', 'supported_sectors',
              'boundary_residual_p90_px512', 'raw_boundary_p90_px512', 'completion_fraction', 'flags']
    with (out / 'fov_audit.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow(dict(file=r['file'], **{k:r['fov_trace'].get(k) for k in fields[1:7]},
                completion_fraction=r['completion_fraction'], flags='; '.join(r['inspection_flags'])))
    page = ('<!doctype html><meta charset="utf-8"><title>D V3 fit480 RGB audit</title>'
        '<style>body{background:#111722;color:#edf3fb;font:17px system-ui;margin:24px}'
        'a{color:#9cd3ff}img{max-width:100%}section{border-top:1px solid #68768a;margin-top:24px}</style>'
        '<h1>D V3 — frozen fit480 RGB audit</h1>'
        f'<p>{len(records)} RGB images; geometry blocked={blocked}; inspection flagged={flagged}. '
        'No GT, validation/test images, D preprocessing or model scores. '
        'All masks remain unapproved for training. Numerical checks are NOT anatomical validation.</p>'
        '<p>Flagged samples appear first. Full traces: <a href="records.json">records.json</a> · '
        '<a href="fov_audit.csv">CSV</a>. Yellow=estimated FOV, not annotation. '
        'Review flags never move/exclude a sample or change its mask.</p>')
    for r in sorted(records, key=lambda r: not bool(r['inspection_flags'])):
        note = '; '.join(r['inspection_flags']) or 'No automatic flags; not anatomical approval'
        failure = '; '.join(r['fov_trace'].get('failures', []))
        page += (f'<section><h2>{html.escape(r["file"])}</h2><p>{html.escape(note+" "+failure)}</p>'
                 f'<a href="{r["board"]}">Full panel</a><br><img loading="lazy" src="{r["board"]}"></section>')
    with (out / 'index.html').open('x', encoding='utf-8') as stream:
        stream.write(page)
    summary['output_sha256'] = {p.relative_to(out).as_posix():file_sha256(p)
        for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'INCOMPLETE.txt'}
    dump_new(out / 'AUDIT_ONLY.json', summary)
    (out / 'INCOMPLETE.txt').unlink()
    return summary


def run(out_path):
    rows, snapshot = load_partition(), reference_snapshot()
    for row in rows:
        require(source_path(row['file']).is_file(), 'Missing frozen fit480 RGB image')
    out = claim_output(out_path)
    records = []
    print('Frozen split55 verified: only fit480 RGB images; no GT/val/test images.', flush=True)
    with (out / 'records.jsonl').open('x', encoding='utf-8') as stream:
        for i, row in enumerate(rows, 1):
            path = source_path(row['file'])
            require(file_sha256(path) == row['image_sha256'], f'Frozen RGB hash differs: {path.name}')
            before = path.stat()
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            require(bgr is not None, f'Unreadable RGB: {path.name}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                fov, record = analyze_rgb(rgb)
            except (ValueError, cv2.error) as exc:
                # Record failure and continue auditing, never omit or substitute a member.
                fov = np.zeros(rgb.shape[:2], bool)
                record = dict(fov_trace=dict(version=VERSION, geometry_pass=False,
                    failures=[str(exc)], status='BLOCKED_INPUT_OR_DETECTION', approved_for_training=False),
                    inspection_flags=['INPUT_OR_DETECTION_ERROR'], completion_fraction=None,
                    source_rgb_unchanged=None, approved_for_training=False)
            after = path.stat()
            require(before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns,
                    'Source image changed while reading')
            record.update(file=row['file'], original_index=int(row['original_index']),
                          source_image_sha256=row['image_sha256'])
            save_board(out, row['file'], rgb, fov, record)
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False)+'\n')
            stream.flush()
            if i % 20 == 0 or record['inspection_flags']:
                print(f'FOV AUDIT {i}/480: {row["file"]} | '
                      f'{"; ".join(record["inspection_flags"]) or "geometry pass"}', flush=True)
    require(all(file_sha256(Path(p)) == h for p,h in snapshot.items()), 'Audit source changed')
    for row in rows:
        require(file_sha256(source_path(row['file'])) == row['image_sha256'], 'RGB changed during audit')
    summary = finish(out, records, snapshot)
    print(json.dumps({k:summary[k] for k in ('n_images','geometry_pass','geometry_blocked','inspection_flagged',
        'unflagged','candidate_status','approved_for_training')}, indent=2), flush=True)
    print(f'Open: {out / "index.html"}\nRGB-ONLY FOV AUDIT COMPLETE; no training/model scores.', flush=True)
    return 1 if summary['geometry_blocked'] else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/D_fov_v3_train480_rgb_audit_v1')
    try:
        sys.exit(run(parser.parse_args().out))
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

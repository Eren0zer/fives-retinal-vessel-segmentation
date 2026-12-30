"""Compare immutable D_v1 with RGB RANSAC FOV on the same fit480 train16 only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from ruamel.yaml import YAML

from ed_qc_common import (ROOT, load_selection, read_pair, source_snapshot, array_hash,
    begin_output, finish_output, write_json, write_page, save_png, board, zoom,
    contour_overlay, fov_overlay, require, file_sha256, model_roi)
from fov_ransac_candidate_v3 import (VERSION, SPEC, D_SPEC, detect_fov,
                                  require_geometry, illum_with_fov)


REFERENCE = ROOT / 'artifacts/qc/D_candidate_train_v1'


def small(image):
    return cv2.resize(image, (512, 512), interpolation=cv2.INTER_NEAREST)


def check_reference(folder, rows):
    require(not (folder / 'INCOMPLETE.txt').exists(), 'D_v1 reference is incomplete')
    meta = json.loads((folder / 'QC_ONLY.json').read_text(encoding='utf-8'))
    require(meta.get('version') == 'D_QC_v1' and meta.get('generation_status') == 'complete'
            and meta.get('candidate_recipe') == D_SPEC, 'D_v1 reference version/recipe differs')
    hashes = meta.get('output_sha256', {})
    require('records.json' in hashes and 'selection.json' in hashes, 'Missing reference identities')
    snapshot = {str(folder / 'QC_ONLY.json'): file_sha256(folder / 'QC_ONLY.json')}
    for rel, digest in hashes.items():
        path = folder / rel
        require(not path.is_symlink() and path.resolve().is_relative_to(folder.resolve()),
                'Redirected D_v1 artifact')
        require(file_sha256(path) == digest, f'D_v1 artifact changed: {rel}')
        snapshot[str(path)] = digest
    for source, info in meta.get('source_snapshot', {}).items():
        path = Path(source)
        require(path.resolve().is_relative_to(ROOT.resolve()) and
                file_sha256(path) == info['sha256'], f'D_v1 source changed: {source}')
        snapshot[str(path)] = info['sha256']
    records = json.loads((folder / 'records.json').read_text(encoding='utf-8'))
    require(len(records) == len(rows) == 16 and
            [r['file'] for r in records] == [r['file'] for r in rows], 'Reference train16/order differs')
    require(json.loads((folder / 'selection.json').read_text(encoding='utf-8')) == rows,
            'Reference selection differs; no substitution')
    return {r['file']: r for r in records}, snapshot


def validate_rois(record, shape):
    native, scaled = record['roi_xywh_native'], record['roi_xywh_512']
    require(set(native) == set(scaled) == {'fine', 'dark', 'edge'}, 'Reference ROI keys differ')
    h, w = shape
    for key, roi in native.items():
        require(len(roi) == 4 and all(type(v) is int for v in roi), 'Invalid reference ROI')
        x, y, cw, ch = roi
        require(x >= 0 and y >= 0 and cw > 0 and ch > 0 and x+cw <= w and y+ch <= h
                and list(model_roi(roi, shape)) == scaled[key], 'Reference ROI mapping differs')


def gt_diagnostics(fov, gt):
    """Offline QC only; this information never enters FOV estimation/selection."""
    require(fov.dtype == bool and gt.dtype == np.uint8 and gt.shape == fov.shape and
            set(np.unique(gt)).issubset({0, 255}), 'Invalid QC GT or FOV')
    positive = gt > 127
    outside = positive & ~fov
    # Distance is expressed on the canonical 512 grid, not native pixel units.
    if fov.any():
        distance = cv2.distanceTransform((~fov).astype(np.uint8), cv2.DIST_L2, 5)
        deep_count = int((outside & (distance.astype(np.float64)*(512.0/gt.shape[0]) > 2.0)).sum())
        distance_status = 'defined'
    else:
        # An empty FOV has no finite distance-to-FOV; do not multiply OpenCV's sentinel.
        deep_count, distance_status = None, 'undefined_empty_fov'
    return dict(gt_pixels=int(positive.sum()), gt_outside_fov_pixels=int(outside.sum()),
                gt_outside_fov_fraction=float(outside.sum()/max(1, positive.sum())),
                gt_more_than_2px512_outside=deep_count, distance_status=distance_status,
                use='offline transformation QC only; not a model score or detector input')


def run(out_path):
    config = ROOT / 'configs/frozen/D_illum_gamma.yaml'
    with config.open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    require(cfg.get('preprocessing_spec') == {'method': 'illum_gamma', 'parameters': D_SPEC}
            and cfg.get('size') == 512 and cfg.get('clahe') is False,
            'Original D config differs; no automatic change')
    rows = load_selection()
    print('Verifying immutable D_v1 records and artifacts; no checkpoint/test files are read...', flush=True)
    refs, reference_hashes = check_reference(REFERENCE, rows)
    snapshot = source_snapshot(rows, __file__)
    extra_paths = [ROOT / 'scripts/fov_ransac_candidate_v3.py',
                   ROOT / 'scripts/fov_ransac_candidate_v2.py',
                   ROOT / 'scripts/prepare_d_ransac_v2_visual_qc.py',
                   ROOT / 'scripts/fov_ransac_candidate.py',
                   ROOT / 'scripts/prepare_d_ransac_visual_qc.py',
                   ROOT / 'tests/test_d_ransac_v3_qc.py',
                   ROOT / 'D_FOV_RANSAC_V3_QC_NOTLARI.md', config]
    extras = {str(p): file_sha256(p) for p in extra_paths}
    # Check every source and saved ROI before claiming a new output directory.
    for row in rows:
        bgr, gt, _ = read_pair(row)
        ref = refs[row['file']]
        validate_rois(ref, gt.shape)
        require(array_hash(gt) == ref['mask_before_sha256'] == ref['mask_after_sha256'],
                'D_v1 GT differs from current source')
        require(not ref.get('hard_error'), 'D_v1 comparison output unavailable; stop without substitution')
    out = begin_output(out_path)
    write_json(out / 'selection.json', rows)
    records, entries, blocked = [], [], []
    for i, row in enumerate(rows, 1):
        name, stem = row['file'], Path(row['file']).stem
        bgr, gt, mask_info = read_pair(row)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        source_before, gt_before = array_hash(bgr), array_hash(gt)
        old_bgr = cv2.imread(str(REFERENCE / 'images' / f'{stem}_D_native.png'), cv2.IMREAD_COLOR)
        old_fov = cv2.imread(str(REFERENCE / 'images' / f'{stem}_FOV_native.png'), cv2.IMREAD_GRAYSCALE)
        require(old_bgr is not None and old_bgr.shape == bgr.shape and old_fov is not None
                and old_fov.shape == gt.shape, 'Invalid D_v1 image geometry')
        fov, trace = detect_fov(rgb)  # Original RGB ONLY. GT is used below, after detection.
        diagnostics = gt_diagnostics(fov, gt)
        error = None
        try:
            require_geometry(trace)
            candidate = cv2.cvtColor(illum_with_fov(bgr, fov), cv2.COLOR_BGR2RGB)
            save_png(out / 'images' / f'{stem}_D_RANSAC_native.png', candidate)
        except ValueError as exc:
            error = str(exc)
            blocked.append({'file': name, 'error': error})
            candidate = np.zeros_like(rgb)  # Board placeholder, never saved as a valid D result.
        require(array_hash(bgr) == source_before and array_hash(gt) == gt_before, 'Source/GT mutated')
        overlay = fov_overlay(rgb, gt, fov, fov)
        old_overlay = fov_overlay(rgb, gt, old_fov > 127, old_fov > 127)
        old = cv2.cvtColor(old_bgr, cv2.COLOR_BGR2RGB)
        raw512, old512, new512, gt512 = map(small, (rgb, old, candidate, gt))
        panels = [(raw512, 'Original RGB', 'Same fixed fit480 source'),
                  (old512, 'Historical D_v1', 'Immutable existing QC output'),
                  (new512, 'D + RGB-preserving FOV' if error is None else 'BLOCKED: no D result',
                   'Same illumination parameters' if error is None else 'Black placeholder; see record'),
                  (small(old_overlay), 'D_v1 FOV / GT', 'Yellow=boundary; red=GT outside'),
                  (small(overlay), 'RANSAC FOV / GT', 'Geometry pass is NOT anatomical approval'),
                  (small(np.repeat((fov*255).astype(np.uint8)[..., None], 3, axis=2)),
                   'RGB exterior + circle completion', trace['status'])]
        rois = refs[name]['roi_xywh_512']
        for key in ('fine', 'dark', 'edge'):
            panels += [(zoom(raw512, rois[key]), f'{key}: original', 'Exact saved D_v1 ROI'),
                       (zoom(old512, rois[key]), f'{key}: D_v1', 'No display enhancement'),
                       (zoom(new512, rois[key]), f'{key}: candidate', 'Check vessels, boundary and color')]
        relative = f'boards/{stem}_D_RANSAC_qc.png'
        with (out / relative).open('xb') as stream:
            board(panels, f'{name} | D FOV candidate | QC ONLY').save(stream, format='PNG', compress_level=3)
        save_png(out / 'images' / f'{stem}_original_RGB.png', rgb)
        save_png(out / 'images' / f'{stem}_GT_native.png', gt)
        save_png(out / 'images' / f'{stem}_RANSAC_FOV_native.png', (fov*255).astype(np.uint8))
        save_png(out / 'images' / f'{stem}_RANSAC_FOV_GT_native.png', overlay)
        records.append(dict(file=name, variant=VERSION, quality_pattern=row['quality_pattern'],
            disease=row['disease'], fov_trace=trace, offline_GT_diagnostics=diagnostics,
            historical_D_diagnostics=refs[name]['diagnostics'], hard_error=error,
            candidate_status='BLOCKED_GEOMETRY' if error else 'REVIEW_REQUIRED',
            approved_for_training=False, illumination_parameters=D_SPEC, mask_source=mask_info,
            source_bgr_before_sha256=source_before, source_bgr_after_sha256=array_hash(bgr),
            mask_before_sha256=gt_before, mask_after_sha256=array_hash(gt),
            roi_xywh_native=refs[name]['roi_xywh_native'], roi_xywh_512=rois, board=relative))
        note = error or ('Geometry checks passed; visual review REQUIRED; GT outside=' +
                         str(diagnostics['gt_outside_fov_pixels']))
        entries.append((name, relative, note))
        print(f'D RANSAC QC {i}/16: {name} | {trace["status"]} | '
              f'GT outside={diagnostics["gt_outside_fov_fraction"]:.4%}', flush=True)
    write_page(out, 'D FOV V3 — observed RGB exterior + circular dark completion',
        'Same 16 fit480 images and saved D_v1 ROIs. Original RGB is the sole detector input. '
        'The mask preserves observed native RGB support and uses a circle only for completion. '
        'Hull support-point definition differs from V2; numeric screens are unchanged, NOT anatomical proof. '
        'Inspect actual outer retina especially 353_G, 222_D, 404_G; also native images. '
        'GT is offline QC only. Failed circles have black D placeholders; no fallback, exclusion or correction. '
        'No E augmentation changes, full preprocessing, training, model scores or validation/test images.', entries)
    require(source_snapshot(rows, __file__) == snapshot and
            all(file_sha256(Path(p)) == h for p, h in {**extras, **reference_hashes}.items()),
            'Source/reference changed during QC; output remains incomplete')
    finish_output(out, records, dict(version='D_RANSAC_QC_v3',
        created_utc=datetime.now(timezone.utc).isoformat(), n_source_pairs=16,
        source_snapshot=snapshot, extra_source_sha256=extras, reference_sha256=reference_hashes,
        fov_spec=SPEC, illumination_parameters=D_SPEC, approved_for_training=False,
        candidate_status='BLOCKED_GEOMETRY' if blocked else 'REVIEW_REQUIRED', hard_errors=blocked,
        training_integration='NONE; no production config/preprocessing changes'),
        ['outer_retina_boundary', 'dark_retina', 'thin_vessels', 'color_halo', 'GT_alignment'])
    print(f'D RANSAC QC GENERATED: 16 comparisons\nOpen: {out / "index.html"}', flush=True)
    print('REVIEW REQUIRED; not approved for training. No full preprocessing or model/test performance.', flush=True)
    if blocked:
        raise ValueError(f'{len(blocked)} FOV geometry failure(s); inspect gallery; no fallback was used')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/D_ransac_candidate_train_v3')
    try:
        run(parser.parse_args().out)
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

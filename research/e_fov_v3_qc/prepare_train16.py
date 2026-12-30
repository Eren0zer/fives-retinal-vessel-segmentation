"""FOV-only E QC on fixed fit16; no augmentation or model execution."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import candidate

ROOT = candidate.ROOT
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'benchmark'))
from ed_qc_common import (load_selection, read_pair, source_snapshot, array_hash, begin_output,
    finish_output, write_json, write_page, save_png, board, zoom, contour_overlay, require, file_sha256)
from datasets.degrade_v2 import estimate_fov as old_estimate

OLD = ROOT/'artifacts/qc/E_candidate_train_v2'
OUT = ROOT/'artifacts/qc/E_fov_v3_train16_v1'


def verify_old():
    require(not (OLD/'INCOMPLETE.txt').exists(), 'Existing V2 QC is incomplete')
    meta = json.loads((OLD/'QC_ONLY.json').read_text(encoding='utf-8'))
    require(meta['generation_status'] == 'complete', 'V2 QC not complete')
    require('records.json' in meta['output_sha256'], 'V2 records not hash bound')
    for relative, expected in meta['output_sha256'].items():
        path = OLD/relative
        require(path.resolve().is_relative_to(OLD.resolve()) and not path.is_symlink() and
                file_sha256(path) == expected, f'Immutable V2 output changed: {relative}')
    return json.loads((OLD/'records.json').read_text(encoding='utf-8'))


def overlay(rgb, mask):
    out = rgb.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    return out


def gt_diagnostics(gt, mask):
    vessel = gt > 127
    total, outside = int(vessel.sum()), int((vessel & ~mask).sum())
    distance = cv2.distanceTransform(np.pad((~mask).astype(np.uint8), 1), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return dict(total_vessel_pixels=total, outside_FOV=outside,
                outside_fraction=outside/total if total else None,
                outside_deeper_than_2px=int((vessel & ~mask & (distance > 2.)).sum()),
                GT_use='offline diagnostics only; never detector input or augmentation selection')


def run():
    require(not OUT.exists(), 'New FOV QC output already exists; no overwrite/reuse')
    rows = load_selection(); old_records = verify_old()
    before = source_snapshot(rows, __file__)
    extra_paths = [Path(candidate.__file__), candidate.SOURCE, ROOT/'benchmark/datasets/degrade_v2.py', OLD/'QC_ONLY.json']
    extra = {str(p): file_sha256(p) for p in extra_paths}
    out = begin_output(OUT)
    write_json(out/'selection.json', rows)
    records, entries, hard_errors = [], [], []
    for row in rows:
        name, stem = row['file'], Path(row['file']).stem
        bgr, native_gt, info = read_pair(row)
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_NEAREST)
        # New FOV is computed from RGB before any GT resize or overlap diagnostics.
        mask, alpha, trace = candidate.estimate_candidate(rgb)
        try:candidate.require_screened(trace)
        except ValueError as exc:hard_errors.append({'file': name, 'error': str(exc)})
        old_mask, old_alpha, old_trace = old_estimate(rgb)
        ref = next(r for r in old_records if r['file'] == name)
        rois = ref['roi_xywh_512']
        gt = cv2.resize(native_gt, (512, 512), interpolation=cv2.INTER_NEAREST)
        require(array_hash(gt) == ref['mask_before_sha256'] and
                old_trace['mask_sha256'] == ref['FOV']['mask_sha256'], 'V2 GT/FOV comparison differs')
        gt_before = array_hash(gt)
        old_gt, new_gt = gt_diagnostics(gt, old_mask), gt_diagnostics(gt, mask)
        require(array_hash(gt) == gt_before, 'QC mutated GT')
        new_overlay, old_overlay = overlay(rgb, mask), overlay(rgb, old_mask)
        annotated = contour_overlay(new_overlay, gt)
        annotated[(gt > 127) & ~mask] = (255, 40, 40)
        difference = rgb.copy()
        difference[mask & ~old_mask] = (0, 210, 255)
        difference[old_mask & ~mask] = (255, 110, 0)
        panels = [(rgb, 'Original RGB / 512 nearest', 'No photometric transformation'),
                  (old_overlay, 'Existing V2 FOV', f'Area {old_mask.mean():.2%}; GT outside={old_gt["outside_FOV"]}'),
                  (new_overlay, 'V3 candidate FOV', f'Area {mask.mean():.2%}; geometry={trace["geometry_pass"]}'),
                  ((mask.astype(np.uint8)*255), 'Candidate mask', 'RGB-only estimate; NOT anatomical GT'),
                  ((alpha*255).astype(np.uint8), 'Unchanged inward 8px blend', 'Alpha only; no augmentation applied'),
                  (annotated, 'Candidate FOV + offline GT', f'Red: GT outside={new_gt["outside_FOV"]}; magenta: GT'),
                  (difference, 'Changed FOV support', 'Cyan=added; orange=removed; inspect outer retina')]
        for key in ('fine', 'edge', 'dark'):
            panels.extend([(zoom(rgb, rois[key]), f'{key}: original', 'Exact saved V2 ROI'),
                           (zoom(old_overlay, rois[key]), f'{key}: old FOV', 'Same coordinates'),
                           (zoom(new_overlay, rois[key]), f'{key}: candidate FOV', 'Check boundary and dark retina')])
        relative = f'boards/{stem}_FOV.png'
        with (out/relative).open('xb') as stream:
            board(panels, f'{name} | E FOV-only candidate | TRAINING BLOCKED').save(stream, format='PNG', compress_level=3)
        save_png(out/f'images/{stem}_FOV.png', mask.astype(np.uint8)*255)
        save_png(out/f'images/{stem}_alpha.png', (alpha*255).astype(np.uint8))
        records.append(dict(file=name, variant='FOV_only', source_rgb512_sha256=array_hash(rgb),
            old_FOV=old_trace, candidate_trace=trace, old_GT=old_gt, candidate_GT=new_gt,
            mask_source=info, mask_before_sha256=gt_before, mask_after_sha256=array_hash(gt),
            roi_xywh_512=rois, roi_xywh_native=ref['roi_xywh_native'], board=relative,
            augmentation_applied=False, training_approved=False))
        entries.append((name, relative, f'Old GT outside {old_gt["outside_FOV"]} -> candidate {new_gt["outside_FOV"]}; geometry {trace["geometry_pass"]}; manual review required'))
        print(f'E FOV QC {len(records)}/16: {name} | area={mask.mean():.2%} | GT outside {old_gt["outside_FOV"]}->{new_gt["outside_FOV"]} | geometry={trace["geometry_pass"]}', flush=True)
    write_page(out, 'E V2 — separate FOV V3 candidate, exact model grid',
        'Fixed fit16 only. Original RGB -> nearest512 -> RGB-only FOV. GT used only in offline diagnostics. '
        'No augmentation, intensity changes, training or test. Area/geometry pass does NOT establish anatomical accuracy. '
        'Inspect 353_G,222_D,404_G outer retina; same saved ROIs. D native-grid results do not validate this grid.', entries)
    require(source_snapshot(rows, __file__) == before and
            all(file_sha256(Path(p)) == expected for p, expected in extra.items()), 'QC source changed')
    verify_old()
    finish_output(out, records, dict(version=candidate.VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
        n_source_pairs=16, input_grid='original RGB -> INTER_NEAREST 512',
        source_snapshot=before, extra_source_sha256=extra, source_V2_manifest_sha256=file_sha256(OLD/'QC_ONLY.json'),
        geometry_pass_count=sum(r['candidate_trace']['geometry_pass'] for r in records), hard_errors=hard_errors,
        training_approved=False, augmentation_policy_changed=False, augmentation_applied=False,
        candidate_status='BLOCKED_GEOMETRY' if hard_errors else 'REVIEW_REQUIRED'),
        ['outer_retina_boundary', 'dark_retina', 'GT_overlap_QC_only', 'FOV_edge', 'fine_vessels'])
    print(f'E FOV QC READY: {out/"index.html"}; REVIEW REQUIRED; no train480 scan/training/test.', flush=True)
    require(not hard_errors, 'Geometry failures recorded; no fallback or sample replacement')


if __name__ == '__main__':
    try:
        argparse.ArgumentParser(description=__doc__).parse_args();run()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True);sys.exit(1)

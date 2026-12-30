"""Visualize the unchanged D candidate and its raw FOV failure modes on train16."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
from ruamel.yaml import YAML

from ed_qc_common import (ROOT, D_SPEC, load_selection, source_snapshot, read_pair, roi_plan,
    checked_d, fov_diagnostics, fov_overlay, synthetic_fov_cases, begin_output, finish_output,
    write_page, board, zoom, contour_overlay, save_png, write_json, require, array_hash)


def small(rgb):
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_NEAREST)


def diagnostic_panels(bgr, mask):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fov, guide, stats = fov_diagnostics(bgr, mask)
    overlay = fov_overlay(rgb, mask, fov, guide)
    return rgb, fov, guide, stats, overlay


def error_gallery(out):
    records, entries = [], []
    for name, bgr, mask in synthetic_fov_cases():
        rgb, fov, _, stats, overlay = diagnostic_panels(bgr, mask)
        try:
            result = cv2.cvtColor(checked_d(bgr), cv2.COLOR_BGR2RGB)
            error = None
        except ValueError as exc:
            result, error = np.zeros_like(rgb), str(exc)
        relative = f'boards/synthetic_{name}.png'
        panels = [(small(rgb), f'Synthetic: {name}', '64x64 fixture enlarged; NOT a FIVES image'),
                  (small(overlay), 'Raw FOV / guide / GT', 'Yellow=boundary, cyan=guide gaps, red=GT outside'),
                  (small(result), 'D result' if error is None else 'BLOCKED: no D output',
                   'gamma=1' if error is None else 'Black panel is placeholder, not a valid result')]
        with (out / relative).open('xb') as stream:
            board(panels, f'D synthetic diagnostic | {name}').save(stream, format='PNG', compress_level=3)
        records.append({'case': name, 'diagnostics': stats, 'error': error,
                        'expected_empty_error': name in ('black', 'threshold15'), 'board': relative})
        entries.append((f'Synthetic — {name}', relative, error or '; '.join(stats['warnings'])))
    write_json(out / 'synthetic_cases.json', records)
    return entries


def run(out_path):
    with (ROOT / 'configs/frozen/D_illum_gamma.yaml').open(encoding='utf-8') as stream:
        config = YAML(typ='safe').load(stream)
    require(config['preprocessing_spec'] == {'method': 'illum_gamma', 'parameters': D_SPEC} and
            config['size'] == 512 and config['clahe'] is False, 'D candidate config differs; no auto-adjustment')
    rows = load_selection()
    snapshot = source_snapshot(rows, __file__)
    samples = [(r, *read_pair(r)) for r in rows]  # Selected 16 pairs only.
    out = begin_output(out_path)
    write_json(out / 'selection.json', rows)
    entries, records, errors = [], [], []
    for i, (row, bgr, mask, mask_info) in enumerate(samples, 1):
        name, stem = row['file'], Path(row['file']).stem
        before = array_hash(mask)
        rgb, fov, guide, stats, overlay = diagnostic_panels(bgr, mask)
        native_rois, rois, roi_warnings = roi_plan(bgr, mask)
        error = None
        try:
            result_bgr = checked_d(bgr, SimpleNamespace(**D_SPEC))
            result = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
            save_png(out / 'images' / f'{stem}_D_native.png', result)
        except ValueError as exc:
            error = str(exc)
            errors.append({'file': name, 'error': error})
            result = np.zeros_like(rgb)  # Display placeholder only; never saved as a D result.
        require(array_hash(mask) == before, 'D QC mutated GT')
        raw512, d512 = small(rgb), small(result)
        gt512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        d_overlay = contour_overlay(d512, gt512)
        panels = [(raw512, 'Original RGB', '512 nearest view'),
                  (d512, 'D gamma=1' if error is None else 'BLOCKED: no valid D output',
                   'Original FOV arithmetic' if error is None else 'Placeholder; inspect records.json'),
                  (small(overlay), 'Raw FOV + guide + GT', 'Yellow=FOV, cyan=guide gap, red=GT outside'),
                  (small(np.repeat((fov*255).astype(np.uint8)[..., None], 3, axis=2)),
                   'Raw FOV mask: gray > 15', 'Median kernel=5; no filling/component selection'),
                  (small(np.repeat(mask[..., None], 3, axis=2)), 'Unchanged ground truth', 'Same coordinates'),
                  (d_overlay, 'D + GT contours', 'Magenta=GT; whole GT retained')]
        for key, label in (('fine', 'Thin vessel'), ('dark', 'Dark retina'), ('edge', 'FOV edge')):
            panels += [(zoom(raw512, rois[key]), f'{label}: original', 'Original-only fixed ROI'),
                       (zoom(d512, rois[key]), f'{label}: D', 'No display contrast enhancement'),
                       (zoom(small(overlay), rois[key]), f'{label}: FOV / GT', 'Inspect interior losses and boundaries')]
        relative = f'boards/{stem}_D_qc.png'
        with (out / relative).open('xb') as stream:
            board(panels, f'{name} | D candidate | IC/Blur/LC={row["quality_pattern"]}').save(
                stream, format='PNG', compress_level=3)
        save_png(out / 'images' / f'{stem}_original_native.png', rgb)
        save_png(out / 'images' / f'{stem}_FOV_native.png', (fov*255).astype(np.uint8))
        save_png(out / 'images' / f'{stem}_FOV_GT_native.png', overlay)
        save_png(out / 'images' / f'{stem}_GT_native.png', mask)
        stats['output_zeroed_inside_guide_pixels'] = int((guide & np.all(result == 0, axis=2)).sum()) if error is None else None
        record = {'file': name, 'variant': 'D_candidate', 'quality_pattern': row['quality_pattern'],
                  'disease': row['disease'], 'diagnostics': stats, 'hard_error': error,
                  'mask_source': mask_info, 'mask_before_sha256': before, 'mask_after_sha256': array_hash(mask),
                  'roi_xywh_native': native_rois, 'roi_xywh_512': rois, 'roi_warnings': roi_warnings,
                  'board': relative, 'candidate_status': 'BLOCKED_ERROR' if error else 'REVIEW_REQUIRED'}
        records.append(record)
        entries.append((name, relative, error or '; '.join(stats['warnings'] + roi_warnings) or 'Manual review still required'))
        print(f'D QC {i}/16: {name} | GT outside FOV={stats["gt_outside_fov_pixels"]} | '
              f'{"BLOCKED" if error else "REVIEW REQUIRED"}', flush=True)
    entries += error_gallery(out)
    intro = ('Only 16 fixed fit480 pairs + six small synthetic diagnostics. '
             'gamma=1, threshold=15, sigma=60, bg_size=512; candidate mathematics unchanged. '
             'Raw FOV has no hole filling or largest-component filtering. Filled guide is display-only, '
             'not a true FOV annotation. Native views are under images/. GT containment is transform QC, '
             'not a model score. No automatic corrections, exclusions or approval.')
    write_page(out, 'D candidate — FOV / illumination visual QC', intro, entries)
    require(source_snapshot(rows, __file__) == snapshot, 'Source/config/protocol changed during QC')
    finish_output(out, records, {'version': 'D_QC_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'n_source_pairs': 16, 'candidate_recipe': D_SPEC, 'source_snapshot': snapshot,
        'candidate_status': 'BLOCKED_ERROR' if errors else 'REVIEW_REQUIRED', 'hard_errors': errors,
        'guard_scope': 'QC wrapper only; production preprocessing math/file unchanged',
        'versions': {'opencv': cv2.__version__, 'numpy': np.__version__}},
        ['FOV_boundary', 'dark_retina_loss', 'GT_outside_FOV', 'thin_vessel_visibility', 'mask_alignment'])
    print(f'D VISUAL QC GENERATED\nOpen: {out / "index.html"}', flush=True)
    print('BLOCKED_ERROR' if errors else 'REVIEW REQUIRED; numerical diagnostics do not approve FOV.', flush=True)
    print('Only 16 train pairs + synthetic fixtures. No model training or official-test performance.', flush=True)
    if errors:
        raise ValueError('Selected candidate has hard FOV errors; see gallery. No usable D dataset was published')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/D_candidate_train_v1')
    run(parser.parse_args().out)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

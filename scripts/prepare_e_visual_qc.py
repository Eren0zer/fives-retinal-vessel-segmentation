"""Generate the predeclared 48 random + 24 stress E candidate QC variants.

Train480 selection only. No model, training, validation/test image or performance access.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from ed_qc_common import (ROOT, load_selection, source_snapshot, read_pair, roi_plan,
    variant_plan, seed_for, photo_pair, array_hash, begin_output, finish_output,
    write_page, board, zoom, contour_overlay, save_png, write_json, require, fov_mask)


def run(out_path):
    rows = load_selection()
    snapshot = source_snapshot(rows, __file__)
    # Decode/preflight only the predeclared 16 fit pairs; no output on input mismatch.
    samples = {}
    for row in rows:
        bgr, mask, mask_info = read_pair(row)
        native_rois, rois, warnings = roi_plan(bgr, mask)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb512 = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_NEAREST)
        gt512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        fov512 = cv2.resize(fov_mask(bgr, 15).astype(np.uint8), (512, 512),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        samples[row['file']] = (rgb, rgb512, gt512, native_rois, rois, warnings, mask_info, fov512)
    plan = variant_plan(rows)
    require(len(plan) == 72 and sum(k == 'random' for _, _, k in plan) == 48, 'Invalid fixed QC count')
    out = begin_output(out_path)
    write_json(out / 'selection.json', rows)
    for name, (rgb, raw, gt, *_) in samples.items():
        stem = Path(name).stem
        save_png(out / 'images' / f'{stem}_native_RGB.png', rgb)
        save_png(out / 'images' / f'{stem}_raw512.png', raw)
        save_png(out / 'images' / f'{stem}_GT512.png', gt)
    records, entries = [], []
    for i, (row, variant, kind) in enumerate(plan, 1):
        name, stem = row['file'], Path(row['file']).stem
        _, raw, gt, native_rois, rois, warnings, mask_info, fov = samples[name]
        seed = seed_for(name, variant) if kind == 'random' else seed_for(name, variant, 'E_STRESS_v1')
        result, returned_gt, trace = photo_pair(raw, gt, seed=seed, kind=kind)
        require(np.array_equal(gt, returned_gt), 'Photometric mask mismatch')
        overlay = contour_overlay(result, gt)
        panels = [(raw, 'Original RGB - model input', '512 nearest; /255 not needed for display'),
                  (result, f'E candidate: {variant}', 'Random draw' if kind == 'random' else 'FORCED QC STRESS; not training probability'),
                  (overlay, 'E + unchanged GT contours', 'Magenta=GT; first inspect views without overlay')]
        for key, label in (('fine', 'Thin-vessel'), ('edge', 'FOV edge'), ('dark', 'Dark retina')):
            panels += [(zoom(raw, rois[key]), f'{label}: original', 'Fixed ROI, chosen before E output'),
                       (zoom(result, rois[key]), f'{label}: E', '512 pixel grid enlarged with nearest'),
                       (zoom(overlay, rois[key]), f'{label}: E + GT', 'Overlay may hide thin vessels')]
        relative = f'boards/{stem}_{variant}.png'
        with (out / relative).open('xb') as stream:
            board(panels, f'{name} | {variant} | IC/Blur/LC={row["quality_pattern"]} | QC ONLY').save(
                stream, format='PNG', compress_level=3)
        save_png(out / 'images' / f'{stem}_{variant}.png', result)
        outside = ~fov
        record = {'file': name, 'variant': variant, 'kind': kind, 'seed': seed,
                  'quality_pattern': row['quality_pattern'], 'disease': row['disease'],
                  'trace': trace, 'mask_source': mask_info, 'roi_xywh_native': native_rois,
                  'roi_xywh_512': rois, 'roi_warnings': warnings, 'board': relative,
                  'source_rgb512_sha256': array_hash(raw), 'result_sha256': array_hash(result),
                  'changed': not np.array_equal(raw, result),
                  'display_diagnostics_not_segmentation_metrics': {
                      'outside_approx_fov_pixels': int(outside.sum()),
                      'outside_mean_before': float(raw[outside].mean()) if outside.any() else None,
                      'outside_mean_after': float(result[outside].mean()) if outside.any() else None,
                      'channel_value_zero_fraction': float((result == 0).mean()),
                      'channel_value_255_fraction': float((result == 255).mean())}}
        records.append(record)
        note = f'seed={seed}; changed={record["changed"]}; ' + '; '.join(warnings)
        entries.append((f'{name} — {variant}', relative, note))
        print(f'E QC {i}/72: {name} | {variant}', flush=True)
    intro = ('48 fixed random realizations + 24 forced stress variants, from only 16 fit480 samples. '
             'Random no-ops are retained. Stress is not the training distribution. '
             'No FOV masking, no recipe adjustment, no validation/test images or model scores. '
             'Native RGB reference and 512 GT are under images/. See records.json for each draw.')
    write_page(out, 'E2/E3 candidate — train-only visual QC', intro, entries)
    require(source_snapshot(rows, __file__) == snapshot, 'Source/config/protocol changed during QC')
    finish_output(out, records, {'version': 'E_QC_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'n_source_pairs': 16, 'n_random': 48, 'n_stress': 24,
        'source_snapshot': snapshot, 'rng': 'Independent CPU generator per variant; sampler not touched',
        'random_seed_rule': 'first 8 hex SHA256(E_QC_v1|filename|random_k), k=1,2,3',
        'stress_seed_rule': 'first 8 hex SHA256(E_STRESS_v1|filename|stress_kind)',
        'versions': {'opencv': cv2.__version__, 'numpy': np.__version__, 'torch': torch.__version__}},
        ['outside_FOV_artifact', 'thin_vessel_visibility', 'color_clipping', 'combined_severity', 'mask_alignment'])
    print(f'E VISUAL QC READY: 48 random + 24 stress variants\nOpen: {out / "index.html"}', flush=True)
    print('REVIEW REQUIRED. Only 16 train pairs; no model, training or official-test performance.', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/E_candidate_train_v1')
    run(parser.parse_args().out)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

"""Fixed train16 C QC only. No training, complete preprocessing or test access."""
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
    contour_overlay, require, file_sha256, crop, model_roi)
from datasets.preprocessing import green_clahe
from utils.data_provenance import recipe_args, transform_identity

SPEC = {'method': 'green_clahe', 'parameters': {'clip': 2.0, 'tile': 8}}


def check_config(cfg):
    require(cfg.get('preprocessing_id') == 'green_clahe' and cfg.get('preprocessing_spec') == SPEC and
            cfg.get('clahe') is False and not cfg.get('quality_aug') and not cfg.get('quality_weight'),
            'C recipe/double-CLAHE/augmentation mismatch')
    require(cfg.get('dataset') == {'type': 'FIVES', 'path': '../data/FIVES_green_clahe', 'args': {}} and
            cfg.get('model') == {'type': 'Unet', 'args': {}} and
            cfg.get('loss') == {'type': 'CE_DiceLoss', 'args': {}}, 'C dataset/model/loss mismatch')
    require(cfg.get('optimizer') == {'type': 'Adam', 'args': {'lr': 1e-4, 'weight_decay': 1e-5}} and
            cfg.get('lr_scheduler') == {'type': 'CosineAnnealingLR', 'args': {'T_max': 70}},
            'C optimizer/scheduler mismatch')
    for key, value in dict(size=512, batch_size=4, epochs=70, random_seed=55, seed=23,
                           seeds=[23, 42, 7], num_workers=2, val_per_epochs=1, threshold=.5,
                           amp=True, tta=False).items():
        require(type(cfg.get(key)) is type(value) and cfg[key] == value, f'C config mismatch: {key}')
    require(cfg.get('split_manifest') == '../data/splits/A_raw_seed23_split55' and
            cfg.get('split_manifest_sha256') == 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444',
            'C split identity mismatch')


def transform_pair(bgr, mask):
    require(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.ndim == 3 and
            bgr.shape[2] == 3 and min(bgr.shape[:2]) > 0, 'Expected nonempty uint8 BGR input')
    require(isinstance(mask, np.ndarray) and mask.dtype == np.uint8 and mask.shape == bgr.shape[:2] and
            set(np.unique(mask)).issubset({0, 255}), 'Expected aligned binary grayscale GT')
    before, gt_hash = array_hash(bgr), array_hash(mask)
    result = green_clahe(bgr, recipe_args(SPEC))
    require(result.shape == bgr.shape and result.dtype == np.uint8 and
            np.array_equal(result[..., 0], result[..., 1]) and
            np.array_equal(result[..., 1], result[..., 2]), 'C output shape/dtype/channels differ')
    require(array_hash(bgr) == before and array_hash(mask) == gt_hash, 'Source/GT mutated')
    return result, {'source_sha256_decoded': before, 'GT_before_sha256': gt_hash,
                    'GT_after_sha256': array_hash(mask), 'output_sha256_decoded': array_hash(result)}


def validate_rois(native, scaled, shape):
    require(set(native) == set(scaled) == {'fine', 'edge', 'dark'}, 'Saved ROI keys differ')
    h, w = shape
    for key, roi in native.items():
        require(len(roi) == 4 and all(type(v) is int for v in roi), 'Invalid native ROI')
        x, y, cw, ch = roi
        require(x >= 0 and y >= 0 and cw > 0 and ch > 0 and x+cw <= w and y+ch <= h,
                'Native ROI outside source')
        require(list(model_roi(roi, shape)) == scaled[key], 'Saved native/512 ROI relation differs')


def saved_rois(rows):
    # Immutable V1 records are read, never changed or re-selected from C output.
    folder = ROOT / 'artifacts/qc/E_candidate_train_v1'
    require(not (folder / 'INCOMPLETE.txt').exists(), 'Source QC is incomplete')
    meta = json.loads((folder / 'QC_ONLY.json').read_text(encoding='utf-8'))
    require(meta.get('generation_status') == 'complete' and
            meta['output_sha256']['records.json'] == file_sha256(folder / 'records.json'),
            'Saved V1 ROI records are not verified')
    records = json.loads((folder / 'records.json').read_text(encoding='utf-8'))
    require(len(records) == 72 and len({(r['file'], r['variant']) for r in records}) == 72,
            'Saved V1 variant count/duplicates differ')
    result = {}
    require({r['file'] for r in records} == {r['file'] for r in rows}, 'Saved ROI image set differs')
    for row in rows:
        group = [r for r in records if r['file'] == row['file']]
        first = group[0]
        require(all(r['roi_xywh_native'] == first['roi_xywh_native'] and
                    r['roi_xywh_512'] == first['roi_xywh_512'] for r in group),
                'Saved ROI coordinates differ between variants')
        result[row['file']] = first
    return result


def run(out_path):
    config = ROOT / 'configs/frozen/C_green_clahe.yaml'
    with config.open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    check_config(cfg)
    rows = load_selection()
    rois = saved_rois(rows)
    snapshot = source_snapshot(rows, __file__)
    refs = [config, ROOT / 'artifacts/qc/E_candidate_train_v1/records.json',
            ROOT / 'artifacts/qc/E_candidate_train_v1/QC_ONLY.json']
    extra = {str(p): file_sha256(p) for p in refs}
    identity = transform_identity()
    # Preflight 16 sources and saved ROI provenance before output creation.
    for row in rows:
        bgr, mask, _ = read_pair(row)
        ref = rois[row['file']]
        validate_rois(ref['roi_xywh_native'], ref['roi_xywh_512'], mask.shape)
        require(array_hash(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (512, 512),
                      interpolation=cv2.INTER_NEAREST)) == ref['source_rgb512_sha256'] and
                array_hash(cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)) ==
                ref['trace']['mask_before_sha256'], 'Saved ROI raw/GT identity differs')
    out = begin_output(out_path)
    write_json(out / 'selection.json', rows)
    entries, records = [], []
    for i, row in enumerate(rows, 1):
        bgr, mask, mask_info = read_pair(row)
        transformed, audit = transform_pair(bgr, mask)
        raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # All C channels identical; BGR/RGB ordering has no numerical effect.
        color_c = cv2.cvtColor(transformed, cv2.COLOR_BGR2RGB)
        raw512 = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
        c512 = cv2.resize(color_c, (512, 512), interpolation=cv2.INTER_NEAREST)
        gt512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        ref = rois[row['file']]
        native, scaled = ref['roi_xywh_native'], ref['roi_xywh_512']
        panels = [(raw512, 'Raw RGB - 512 nearest', 'Reference; no CLAHE'),
                  (c512, 'C green CLAHE - 512 nearest', 'clip2/tile8 once at native resolution'),
                  (contour_overlay(c512, gt512), 'C + unchanged GT', 'Magenta contours; inspect without overlay first')]
        for key in ('fine', 'dark', 'edge'):
            panels += [(zoom(raw512, scaled[key]), f'{key}: original', 'Exact saved V1 ROI; nearest zoom'),
                       (zoom(c512, scaled[key]), f'{key}: C', 'No display enhancement'),
                       (zoom(contour_overlay(c512, gt512), scaled[key]), f'{key}: C + GT', 'Overlay can hide fine vessels')]
        for key in ('fine', 'dark', 'edge'):
            panels += [(crop(raw, native[key]), f'{key}: native RGB', '1:1 native pixels'),
                       (crop(color_c, native[key]), f'{key}: native C', 'Same coordinates; 1:1 pixels'),
                       (contour_overlay(crop(color_c, native[key]), crop(mask, native[key])),
                        f'{key}: native C + GT', 'Same original GT; no FOV mask applied')]
        stem = Path(row['file']).stem
        relative = f'boards/{stem}_C_qc.png'
        with (out / relative).open('xb') as stream:
            board(panels, f'{row["file"]} | C candidate | {row["quality_pattern"]} | TRAIN QC ONLY').save(
                stream, format='PNG', compress_level=3)
        save_png(out / 'images' / f'{stem}_original_RGB.png', raw)
        save_png(out / 'images' / f'{stem}_C_native.png', color_c)
        save_png(out / 'images' / f'{stem}_GT_native.png', mask)
        records.append({'file': row['file'], 'variant': 'C_green_clahe', 'recipe': SPEC, **audit,
                        'mask_source': mask_info, 'roi_xywh_native': native, 'roi_xywh_512': scaled,
                        'roi_warnings': ref.get('roi_warnings', []), 'board': relative,
                        'GT_note': 'QC display only; not a transformation input',
                        'FOV_note': 'No FOV masking. Saved ROIs are historical display regions, not verified FOV.'})
        entries.append((row['file'], relative, 'IC/Blur/LC=' + row['quality_pattern'] + '; ' +
                        '; '.join(ref.get('roi_warnings', []))))
        print(f'C QC {i}/16: {row["file"]}', flush=True)
    write_page(out, 'C green-channel CLAHE — fixed train16 QC',
        'clip2/tile8; green-only replicated into three identical channels, so loss of RGB color is intentional. '
        'Same 16 fit480 sources and saved ROIs; no FOV mask. Inspect native images as well as 512 panels, '
        'especially 143_A/353_G/404_G. No training, validation/test images, model scores or full600 preprocessing.', entries)
    require(source_snapshot(rows, __file__) == snapshot and transform_identity() == identity and
            all(file_sha256(Path(p)) == h for p, h in extra.items()), 'Source/config/ROI code changed during QC')
    finish_output(out, records, {'version': 'C_QC_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_snapshot': snapshot, 'extra_source_sha256': extra, 'recipe': SPEC,
        'transform_identity': identity, 'n_source_pairs': 16, 'status_note': 'Human QC required; no training approval'},
        ['thin_vessel_visibility', 'dark_retina', 'noise_excess_contrast', 'outside_FOV_artifact', 'GT_alignment'])
    print(f'C VISUAL QC READY: 16 fixed train pairs\nOpen: {out / "index.html"}', flush=True)
    print('REVIEW REQUIRED. No full dataset preprocessing, training or official-test performance.', flush=True)


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/C_candidate_train_v1')
        run(parser.parse_args().out)
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

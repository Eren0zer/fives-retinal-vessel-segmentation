"""E_v2 candidate QC: 48 gate-matched + 24 stress + 16 independent draws.

Does not import a model or run training/evaluation. Existing V1 outputs are read-only.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import cv2
import numpy as np

from ed_qc_common import (ROOT, load_selection, read_pair, source_snapshot, array_hash,
    begin_output, finish_output, write_json, write_page, save_png, board, zoom,
    contour_overlay, seed_for, generator, require, variant_plan, file_sha256)
from datasets.degrade_v2 import augment_v2, estimate_fov, RECIPE, FOVError

V1 = ROOT / 'artifacts/qc/E_candidate_train_v1'
OUT = ROOT / 'artifacts/qc/E_candidate_train_v2'
PRIORITY = ('143_A.png', '453_N.png', '588_N.png', '222_D.png', '323_G.png', '353_G.png', '404_G.png')
V1_OPEN_NOOP = {('389_G.png', 'random_2'), ('82_A.png', 'random_1')}


def v1_gate_summary(records):
    """Keep recorded gate state distinct from selected operations/pixel changes."""
    random = [r for r in records if r['kind'] == 'random']
    require(len(random) == 48, 'V1 random variant count differs')
    for r in random:
        trace = r['trace']
        require(type(trace['active']) is bool and type(r['changed']) is bool and
                trace['gate_probability'] == 0.5 and 0 <= trace['gate_draw'] < 1 and
                trace['active'] == (trace['gate_draw'] < 0.5), 'V1 gate/draw/type mismatch')
        require(set(trace['operations']) == ({'blur', 'contrast', 'illumination', 'brightness', 'noise'}
                if trace['active'] else set()) and
                all(type(op['active']) is bool for op in trace['operations'].values()),
                'V1 operation trace differs')
        require(trace['active'] or not r['changed'], 'V1 closed gate has changed pixels')
    opened = sum(r['trace']['active'] for r in random)
    changed = sum(r['changed'] for r in random)
    no_ops = {(r['file'], r['variant']) for r in random if r['trace']['active'] and
              not any(op['active'] for op in r['trace']['operations'].values())}
    require(opened == 25, 'V1 25-open/23-closed gates differ; no silent rematching')
    require(changed == 23, 'V1 23-changed/25-unchanged images differ')
    require(no_ops == V1_OPEN_NOOP and all(not r['changed'] for r in random
            if (r['file'], r['variant']) in no_ops), 'V1 open-gate/no-operation cases differ')
    return {'gate_open': opened, 'gate_closed': 48-opened, 'images_changed': changed,
            'images_unchanged': 48-changed,
            'gate_open_no_operation': [{'file': n, 'variant': v} for n, v in sorted(no_ops)],
            'matching_scope': 'image + recorded gate ONLY; V2 may change V1 open-gate no-ops'}


def verify_v1(folder, rows):
    import json
    require(not (folder / 'INCOMPLETE.txt').exists(), 'V1 QC incomplete')
    manifest = json.loads((folder / 'QC_ONLY.json').read_text(encoding='utf-8'))
    require(manifest['generation_status'] == 'complete' and manifest['n_random'] == 48 and
            manifest['n_stress'] == 24, 'Unexpected V1 bundle')
    for name, digest in manifest['output_sha256'].items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()) and not path.is_symlink(), 'Redirected V1 artifact')
        require(file_sha256(path) == digest, f'Changed V1 artifact: {name}')
    require(manifest['output_sha256'].get('records.json') == file_sha256(folder / 'records.json'),
            'V1 records not bound to its manifest')
    records = json.loads((folder / 'records.json').read_text(encoding='utf-8'))
    expected = {(r['file'], v) for r, v, _ in variant_plan(rows)}
    lookup = {(r['file'], r['variant']): r for r in records}
    require(len(records) == len(lookup) == 72 and set(lookup) == expected, 'V1 variant set differs')
    v1_gate_summary(records)
    for r in records:
        require(r['trace']['mask_before_sha256'] == r['trace']['mask_after_sha256'] and
                r['trace']['mask_unchanged'], 'V1 mask integrity mismatch')
        require(f'images/{Path(r["file"]).stem}_{r["variant"]}.png' in manifest['output_sha256'],
                'V1 comparison image not in verified bundle')
    return lookup, manifest


def plan_v2(rows):
    return [(r, v, 'matched' if k == 'random' else 'stress', k) for r, v, k in variant_plan(rows)] + [
        (r, 'independent_1', 'independent', 'random') for r in rows]


def load_png_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (512, 512, 3), f'Invalid V1 image: {path.name}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def validate_rois(rois):
    require(set(rois) == {'fine', 'edge', 'dark'}, 'V1 ROI keys differ')
    for roi in rois.values():
        require(len(roi) == 4 and all(type(v) is int for v in roi), 'Invalid V1 ROI values')
        x, y, w, h = roi
        require(x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= 512 and y+h <= 512,
                'V1 ROI outside model grid')


def run():
    rows = load_selection()
    print('Verifying immutable V1 artifacts; no model/test files are read...', flush=True)
    lookup, old_manifest = verify_v1(V1, rows)
    gate_summary = v1_gate_summary(list(lookup.values()))
    print('V1 VERIFIED: gates open=25 closed=23; images changed=23 unchanged=25. '
          'Open-gate no-ops: 389_G_random_2, 82_A_random_1; V2 may change these.', flush=True)
    before = source_snapshot(rows, __file__)
    extra_paths = [ROOT / 'benchmark/datasets/degrade_v2.py', V1 / 'QC_ONLY.json']
    extra = {str(p): file_sha256(p) for p in extra_paths}
    samples = {}
    for row in rows:
        bgr, gt, mask_info = read_pair(row)
        raw = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_NEAREST)
        gt = cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST)
        ref = lookup[(row['file'], 'random_1')]
        rois = ref['roi_xywh_512']
        validate_rois(rois)
        for record in (v for (n, _), v in lookup.items() if n == row['file']):
            require(record['roi_xywh_512'] == rois and record['roi_xywh_native'] == ref['roi_xywh_native'] and
                    record['source_rgb512_sha256'] == array_hash(raw) and
                    record['trace']['mask_before_sha256'] == array_hash(gt), 'V1 source/ROI/GT mismatch')
        mask, alpha, fov = estimate_fov(raw)
        samples[row['file']] = (raw, gt, mask_info, rois, ref['roi_xywh_native'], mask, alpha, fov)
    out = begin_output(OUT)
    write_json(out / 'selection.json', rows)
    write_json(out / 'recipe.json', RECIPE)
    write_json(out / 'V1_gate_summary.json', gate_summary)
    entries, records, fov_reports, hard_errors = [], [], [], []
    for row in rows:
        name, stem = row['file'], Path(row['file']).stem
        raw, gt, _, _, _, mask, alpha, fov = samples[name]
        overlay = contour_overlay(raw, gt)
        boundary = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        overlay[boundary] = (255, 255, 0)
        mask_rgb = np.repeat((mask.astype(np.uint8)*255)[..., None], 3, axis=2)
        alpha_rgb = np.repeat(np.rint(alpha*255).astype(np.uint8)[..., None], 3, axis=2)
        relative = f'boards/{stem}_FOV.png'
        with (out / relative).open('xb') as stream:
            board([(raw, 'Original RGB', 'FOV is computed only from this input'),
                   (mask_rgb, 'Estimated filled FOV', 'Not an anatomical FOV annotation'),
                   (alpha_rgb, 'Inward 8px smoothstep weight', 'Outside=0; interior=1'),
                   (overlay, 'FOV boundary and GT', 'GT is display-only; never used for FOV'),
                   (zoom(overlay, samples[name][3]['dark']), 'Saved V1 dark ROI', 'Check missing retina / incorrect filled areas'),
                   (zoom(overlay, samples[name][3]['edge']), 'Saved V1 edge ROI', 'Check mask and transition band')],
                  f'{name} | FOV REVIEW REQUIRED').save(stream, format='PNG', compress_level=3)
        save_png(out / 'images' / f'{stem}_FOV.png', mask.astype(np.uint8)*255)
        save_png(out / 'images' / f'{stem}_weight.png', np.rint(alpha*255).astype(np.uint8))
        save_png(out / 'images' / f'{stem}_GT512.png', gt)
        save_png(out / 'images' / f'{stem}_raw512.png', raw)
        outside_gt = int(((gt > 127) & ~mask).sum())
        fov_reports.append({'file': name, **fov, 'GT_outside_estimate_pixels_QC_only': outside_gt,
                            'manual_priority': name in PRIORITY, 'visual_acceptance': 'PENDING'})
        entries.append((f'FOV — {name}', relative, '; '.join(fov['warnings']) or 'Manual review still required'))
    plan = plan_v2(rows)
    require(len(plan) == 88, 'Invalid V2 QC count')
    for i, (row, variant, group, kind) in enumerate(plan, 1):
        name, stem = row['file'], Path(row['file']).stem
        raw, gt, mask_info, rois, native_rois, mask, _, fov = samples[name]
        mask_before, raw_before = array_hash(gt), array_hash(raw)
        old = lookup.get((name, variant))
        old_rgb = raw if old is None else load_png_rgb(V1 / 'images' / f'{stem}_{variant}.png')
        if old is not None:
            require(array_hash(old_rgb) == old['result_sha256'], 'Decoded V1 image differs')
        seed = seed_for(name, variant, f'E_QC_v2_{group}')
        override = old['trace']['active'] if group == 'matched' else None
        error, trace = None, None
        try:
            result, trace = augment_v2(raw, generator=generator(seed), gate_override=override,
                                      stress=kind if group == 'stress' else None, diagnostic_preview=True)
            require(np.array_equal(result[~mask], raw[~mask]), 'V2 changed outside-FOV RGB')
            save_png(out / 'images' / f'{stem}_{group}_{variant}.png', result)
        except FOVError as exc:
            error = str(exc)
            hard_errors.append({'file': name, 'variant': variant, 'error': error})
            result = np.zeros_like(raw)  # Visible placeholder, not saved as an augmentation.
        require(array_hash(raw) == raw_before and array_hash(gt) == mask_before, 'Input/GT mutated')
        note = ('Image + gate matched ONLY; operations, severity and RNG differ' if group == 'matched' else
                'Independent V2 distribution; no V1 counterpart' if group == 'independent' else
                'Forced stress; V1 and V2 stress recipes differ, NOT random training draws')
        is_v1_open_noop = group == 'matched' and (name, variant) in V1_OPEN_NOOP
        if is_v1_open_noop:
            note += '; V1 gate OPEN, all operations unselected, pixels unchanged; V2 may change'
        panels = [(raw, 'Original RGB', 'Same 512 input'),
                  (old_rgb, 'V1' if old is not None else 'Original reference; no V1 match', note),
                  (result, 'V2 candidate' if not error else 'BLOCKED — placeholder only', error or 'Not approved for training')]
        for key in ('fine', 'edge', 'dark'):
            panels += [(zoom(raw, rois[key]), f'{key}: original', 'Exact saved V1 ROI'),
                       (zoom(old_rgb, rois[key]), f'{key}: V1' if old else f'{key}: original reference', 'Unchanged comparison pixels'),
                       (zoom(result, rois[key]), f'{key}: V2', 'Nearest zoom; inspect without GT overlay')]
        panels += [(contour_overlay(raw, gt), 'Original + GT', 'Magenta=GT'),
                   (contour_overlay(old_rgb, gt), 'V1/reference + GT', 'Same GT'),
                   (contour_overlay(result, gt), 'V2 + GT', 'Mask preservation is NOT visual acceptance')]
        relative = f'boards/{stem}_{group}_{variant}.png'
        with (out / relative).open('xb') as stream:
            board(panels, f'{name} | {group}/{variant} | QC CANDIDATE').save(stream, format='PNG', compress_level=3)
        records.append({'file': name, 'variant': f'{group}/{variant}', 'group': group, 'seed': seed,
            'manual_priority': name in PRIORITY, 'matching_scope': note,
            'v1_gate': override, 'v1_gate_draw': old['trace'].get('gate_draw') if group == 'matched' else None,
            'v1_image_changed': old['changed'] if old is not None else None,
            'v1_open_gate_no_operation': is_v1_open_noop,
            'trace': trace, 'hard_error': error, 'mask_source': mask_info,
            'mask_before_sha256': mask_before, 'mask_after_sha256': array_hash(gt),
            'roi_xywh_512': rois, 'roi_xywh_native': native_rois, 'FOV': fov,
            'outside_FOV_exact': None if error else bool(np.array_equal(result[~mask], raw[~mask])),
            'changed': None if error else not np.array_equal(result, raw),
            'result_sha256': None if error else array_hash(result), 'board': relative})
        entries.append((f'{name} — {group}/{variant}', relative, note + (' | ' + error if error else '')))
        print(f'E V2 QC {i}/88: {name} | {group}/{variant}' + (' | BLOCKED' if error else ''), flush=True)
    write_json(out / 'fov_review.json', fov_reports)
    write_page(out, 'E_v2 candidate — V1 comparison and independent QC',
        '48 image/gate-matched panels (25 open/23 closed gates; V1 images 23 changed/25 unchanged), '
        '389_G_random_2 and 82_A_random_1 were open-gate no-ops; V2 may change them. 24 forced stress panels, '
        '16 independent V2 draws; same 16 fit images and saved ROIs. '
        'FOV warnings permit DIAGNOSTIC PREVIEW ONLY; no method/training approval. '
        'FOV pages precede variants. Priority: 143_A,453_N,588_N,222_D,323_G,353_G,404_G.', entries)
    require(source_snapshot(rows, __file__) == before and
            all(file_sha256(Path(p)) == h for p, h in extra.items()), 'Sources changed during QC')
    # Recheck immutable V1 artifacts; mutable user review is deliberately excluded.
    verify_v1(V1, rows)
    finish_output(out, records, {'version': 'E_QC_v2', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'n_source_pairs': 16, 'n_gate_matched': 48, 'matched_gates_active': 25,
        'matched_gates_inactive': 23, 'V1_gate_summary': gate_summary,
        'n_stress': 24, 'n_independent': 16, 'recipe': RECIPE,
        'source_snapshot': before, 'extra_source_sha256': extra,
        'V1_manifest_sha256': file_sha256(V1 / 'QC_ONLY.json'),
        'candidate_status': 'BLOCKED_ERROR' if hard_errors else 'REVIEW_REQUIRED', 'hard_errors': hard_errors,
        'rng': 'Independent CPU generators; full before/after states in traces; no sampler/global RNG use'},
        ['FOV_estimate', 'outside_FOV_artifact', 'halo_edge', 'thin_vessel_visibility',
         'noise_contrast_color', 'GT_alignment', 'combined_severity'])
    print(f'E V2 VISUAL QC GENERATED: 48 matched + 24 stress + 16 independent\nOpen: {out / "index.html"}', flush=True)
    print('BLOCKED_ERROR' if hard_errors else 'REVIEW REQUIRED; not approved for training.', flush=True)
    if hard_errors:
        raise FOVError('Invalid FOV estimates: gallery contains BLOCKED placeholders, not usable augmentations')


if __name__ == '__main__':
    try:
        argparse.ArgumentParser(description=__doc__).parse_args()
        run()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

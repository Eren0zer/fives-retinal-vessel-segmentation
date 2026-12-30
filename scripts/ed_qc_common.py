"""Shared train-only QC utilities. Importing this module does not read data."""
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
from types import SimpleNamespace
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version
import torch
from skimage import __version__ as skimage_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from datasets.degrade import degrade
from datasets.preprocessing import fov_mask, illum_gamma
from utils.split_manifest import require, file_sha256, read_rows
from prepare_b_visual_qc import (select_samples, choose_rois, model_roi, crop,
                                 contour_overlay, panel, font, save_png, write_json)

EXPECTED = ('56_A.png', '195_D.png', '389_G.png', '588_N.png', '99_A.png',
            '165_D.png', '453_N.png', '82_A.png', '294_D.png', '379_G.png',
            '143_A.png', '166_D.png', '222_D.png', '323_G.png', '353_G.png', '404_G.png')
SENTINELS = ('99_A.png', '222_D.png', '353_G.png', '404_G.png')
STRESS = ('blur', 'contrast', 'illumination', 'brightness', 'noise', 'combined')
D_SPEC = dict(sigma=60.0, bg_size=512, gamma=1.0, fov_thresh=15)


def runtime_versions():
    return {'python': platform.python_version(), 'opencv': cv2.__version__,
            'numpy': np.__version__, 'torch': str(torch.__version__),
            'pillow': pillow_version, 'skimage': skimage_version}


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def seed_for(file, variant, namespace='E_QC_v1'):
    return int(hashlib.sha256(f'{namespace}|{file}|{variant}'.encode()).hexdigest()[:8], 16)


def generator(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


def variant_plan(rows):
    return [(r, f'random_{k}', 'random') for r in rows for k in (1, 2, 3)] + [
        (r, f'stress_{kind}', kind) for r in rows if r['file'] in SENTINELS for kind in STRESS]


def stress_variant(rgb, kind, seed):
    """QC-only forced endpoints; never an alternative training augmentation."""
    require(kind in STRESS, 'Unknown stress profile')
    out = rgb.astype(np.float32)
    h, w = out.shape[:2]
    active = STRESS[:-1] if kind == 'combined' else (kind,)
    if 'blur' in active:
        out = cv2.GaussianBlur(out, (0, 0), 3.0)
    if 'contrast' in active:
        mean = out.mean()
        out = 0.5 * (out - mean) + mean
    if 'illumination' in active:
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((yy - h * 0.3)**2 + (xx - w * 0.3)**2) / (0.5 * max(h, w))
        out = out * (1.0 - 0.7 * np.clip(r, 0.0, 1.0)**2)[..., None]
    if 'brightness' in active:
        out = out * 0.5
    if 'noise' in active:
        out = out + torch.randn(out.shape, generator=generator(seed)).numpy() * 8.0
    trace = {'kind': 'forced QC stress, NOT a random training draw', 'active': list(active),
             'blur_sigma': 3.0, 'contrast_alpha': 0.5, 'center_xy': [0.3*w, 0.3*h],
             'illumination_strength': 0.7, 'brightness_factor': 0.5, 'noise_sigma': 8.0,
             'noise_seed': seed, 'parameters_apply_only_to_active_operations': True}
    return np.clip(out, 0, 255).astype(np.uint8), trace


def photo_pair(rgb, mask, *, seed, kind='random'):
    """Audit that photometry changes neither input arrays nor mask bytes."""
    require(rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8 and
            mask.shape == rgb.shape[:2] and mask.dtype == np.uint8,
            'Invalid image/mask geometry or dtype')
    before_image, before_mask = array_hash(rgb), array_hash(mask)
    if kind == 'random':
        trace = {}
        result = degrade(rgb, generator=generator(seed), trace=trace)
    else:
        result, trace = stress_variant(rgb, kind, seed)
    require(result.shape == rgb.shape and result.dtype == np.uint8 and np.isfinite(result).all(),
            'Photometry changed geometry/dtype or produced nonfinite output')
    require(array_hash(rgb) == before_image and array_hash(mask) == before_mask,
            'Photometry mutated the source image or mask')
    return result, mask.copy(), {**trace, 'mask_before_sha256': before_mask,
                                'mask_after_sha256': array_hash(mask), 'mask_unchanged': True}


def load_selection():
    rows = select_samples()  # Verifies pinned split/quality metadata; decodes no images.
    require(tuple(r['file'] for r in rows) == EXPECTED, 'Fixed 16 selection differs; no substitution')
    saved = ROOT / 'artifacts/qc/B_lab_clahe_train_seed23_v1/selection.csv'
    require(read_rows(saved) == rows, 'Existing B selection differs; stop without repair')
    return rows


def validate_bgr(bgr):
    require(isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[2] == 3 and
            bgr.dtype == np.uint8 and min(bgr.shape[:2]) >= 5, 'Invalid BGR image/shape/dtype')


def read_pair(row):
    root = ROOT / 'data/FIVES/train'
    paths = [root / kind / row['file'] for kind in ('Original', 'Ground truth')]
    for path, key in zip(paths, ('reference_image_sha256', 'reference_mask_sha256')):
        require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), 'Redirected source')
        require(file_sha256(path) == row[key], f'Source hash differs: {path.name}')
    bgr = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(paths[1]), cv2.IMREAD_GRAYSCALE)
    validate_bgr(bgr)
    require(mask is not None and mask.shape == bgr.shape[:2] and
            set(np.unique(mask)).issubset({0, 255}), 'Invalid/misaligned binary mask')
    with Image.open(paths[1]) as im:
        info = {'mode': im.mode}
        if 'A' in im.getbands():
            alpha = np.asarray(im.getchannel('A'))
            info.update(alpha_min=int(alpha.min()), alpha_max=int(alpha.max()))
            require(np.all(alpha == 255), 'Nonopaque mask alpha requires review; no silent conversion')
    return bgr, mask, info


def source_snapshot(rows, script):
    paths = [Path(__file__), Path(script), ROOT / 'scripts/prepare_b_visual_qc.py',
             ROOT / 'benchmark/datasets/degrade.py', ROOT / 'benchmark/datasets/preprocessing.py',
             ROOT / 'benchmark/utils/split_manifest.py', ROOT / 'FIVES_BILIMSEL_PROTOKOL.md',
             ROOT / 'configs/frozen/D_illum_gamma.yaml', ROOT / 'data/quality.csv',
             ROOT / 'artifacts/qc/B_lab_clahe_train_seed23_v1/selection.csv']
    paths += [ROOT / 'data/splits/A_raw_seed23_split55' / n for n in
              ('split.json', 'dataset_order.csv', 'train.csv', 'val.csv')]
    paths += [ROOT / 'data/FIVES/train' / kind / r['file'] for r in rows
              for kind in ('Original', 'Ground truth')]
    return {str(p): {'sha256': file_sha256(p), 'mtime_ns': p.stat().st_mtime_ns} for p in paths}


def begin_output(path, allowed=None):
    allowed = (ROOT / 'artifacts/qc' if allowed is None else Path(allowed)).resolve()
    out = Path(path).resolve()
    require(out != allowed and out.is_relative_to(allowed), 'Output must stay below artifacts/qc')
    require(not out.exists(), 'Output exists; choose a NEW --out. No overwrite/reuse')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'INCOMPLETE.txt').write_text('QC generation incomplete; not approved training data.\n', encoding='utf-8')
    for name in ('boards', 'images'):
        (out / name).mkdir()
    return out


def finish_output(out, records, context, review_fields):
    write_json(out / 'records.json', records)
    fields = ['file', 'variant', *review_fields, 'decision', 'notes']
    with (out / 'review.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({'file': r['file'], 'variant': r['variant']} for r in records)
    outputs = {p.relative_to(out).as_posix(): file_sha256(p) for p in sorted(out.rglob('*'))
               if p.is_file() and p.name not in ('INCOMPLETE.txt', 'review.csv')}
    write_json(out / 'QC_ONLY.json', {**context, 'generation_status': 'complete',
               'versions': runtime_versions(),
               'candidate_status': context.get('candidate_status', 'REVIEW_REQUIRED'),
               'purpose': 'visual QC; NOT training data',
               'output_sha256': outputs,
               'review_csv': 'Mutable user observations; deliberately outside immutable output hashes'})
    (out / 'INCOMPLETE.txt').unlink()


def write_page(out, title, intro, entries):
    page = '<!doctype html><html lang="tr"><meta charset="utf-8"><title>' + html.escape(title) + '</title>'
    page += '<style>body{background:#111722;color:#edf3fb;font:17px system-ui;margin:24px}a{color:#9cd3ff}img{max-width:100%;height:auto}section{border-top:1px solid #68768a;margin-top:32px}</style>'
    page += f'<h1>{html.escape(title)}</h1><p>{html.escape(intro)}</p>'
    page += '<p>Panoları gerçek boyutta açın; tarayıcı küçültmesi ince damarları gizleyebilir. Magenta=GT; sarı=ham FOV sınırı. FOV gerçek anotasyon değildir. Overlay damarları örtebilir; önce overlaysiz görüntüye bakın.</p>'
    page += '<p><a href="review.csv">İnceleme CSV</a> · <a href="records.json">Parametreler ve tanılar</a></p>'
    for title_, path, note in entries:
        page += f'<section><h2>{html.escape(title_)}</h2><p>{html.escape(note)}</p><a href="{path}">Panoyu gerçek boyutta aç</a><br><img loading="lazy" src="{path}" alt="{html.escape(title_)}"></section>'
    (out / 'index.html').write_text(page + '</html>', encoding='utf-8')


def board(panels, heading):
    width, height = 3*512 + 4*12, ((len(panels)+2)//3)*(512+64+12) + 64
    canvas = Image.new('RGB', (width, height), (12, 15, 22))
    ImageDraw.Draw(canvas).text((12, 10), heading, font=font(23), fill='white')
    for i, (image, title, note) in enumerate(panels):
        require(image.shape[0] <= 512 and image.shape[1] <= 512, 'Panel larger than 512')
        canvas.paste(panel(image, title, note), (12 + (i % 3)*524, 64 + (i//3)*588))
    return canvas


def zoom(image, roi):
    return cv2.resize(crop(image, roi), (384, 384), interpolation=cv2.INTER_NEAREST)


def dark_roi(bgr, fine):
    """Darkest original-only interior tile; fallback is explicit, never output-driven."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    fov = fov_mask(bgr, 15)
    h, w = gray.shape
    size = min(384, h, w)
    options = []
    for y in sorted(set(range(0, h-size+1, 128)) | {h-size}):
        for x in sorted(set(range(0, w-size+1, 128)) | {w-size}):
            if fov[y:y+size, x:x+size].mean() >= .8:
                options.append((float(gray[y:y+size, x:x+size].mean()), y, x))
    if not options:
        return fine, ['No eligible dark interior ROI; thin ROI fallback']
    _, y, x = min(options)
    return (x, y, size, size), []


def roi_plan(bgr, mask):
    fine, edge, _, warnings = choose_rois(bgr, mask)
    dark, extra = dark_roi(bgr, fine)
    native = {'fine': fine, 'edge': edge, 'dark': dark}
    return native, {k: model_roi(v, mask.shape) for k, v in native.items()}, warnings + extra


def fov_diagnostics(bgr, mask, threshold=15):
    validate_bgr(bgr)
    require(mask.shape == bgr.shape[:2] and set(np.unique(mask)).issubset({0, 255}), 'Invalid GT')
    fov = fov_mask(bgr, threshold)
    binary = fov.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    guide = np.zeros_like(binary)
    if contours:
        cv2.drawContours(guide, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    components = cv2.connectedComponents(binary, connectivity=8)[0] - 1
    outside = (mask > 127) & ~fov
    missing = (guide > 0) & ~fov
    warnings = []
    if outside.any():
        warnings.append('GT_OUTSIDE_RAW_FOV: manual review; never auto-drop/correct')
    if components > 1:
        warnings.append('MULTIPLE_FOV_COMPONENTS')
    if missing.any():
        warnings.append('MISSING_PIXELS_IN_FILLED_GUIDE: guide is NOT ground truth FOV')
    holes = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[1]
    holes = 0 if holes is None else int(np.count_nonzero(holes[0, :, 3] >= 0))
    stats = {'fov_pixels': int(fov.sum()), 'fov_fraction': float(fov.mean()),
             'components': components, 'holes': holes,
             'guide_minus_raw_pixels': int(missing.sum()), 'gt_pixels': int((mask > 127).sum()),
             'gt_outside_fov_pixels': int(outside.sum()),
             'gt_outside_fov_fraction': float(outside.sum()/max(1, (mask > 127).sum())),
             'warnings': warnings, 'empty_fov': not bool(fov.any())}
    return fov, guide.astype(bool), stats


def checked_d(bgr, args=None):
    """QC guard only; original FOV and illumination arithmetic remain untouched."""
    validate_bgr(bgr)
    args = SimpleNamespace(**D_SPEC) if args is None else args
    require(fov_mask(bgr, args.fov_thresh).any(), 'EMPTY_FOV: candidate stopped before transform')
    before = array_hash(bgr)
    result = illum_gamma(bgr, args)
    require(result.shape == bgr.shape and result.dtype == np.uint8 and np.isfinite(result).all(),
            'Invalid D output')
    require(array_hash(bgr) == before, 'D mutated its source')
    return result


def fov_overlay(rgb, mask, fov, guide):
    result = contour_overlay(rgb, mask)
    boundary = cv2.morphologyEx(fov.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    result[boundary] = (255, 255, 0)
    result[(guide & ~fov)] = (0, 170, 255)
    result[(mask > 127) & ~fov] = (255, 40, 40)
    return result


def synthetic_fov_cases():
    """Small diagnostic fixtures; no FIVES access or model computation."""
    n = 64
    zero = np.zeros((n, n, 3), np.uint8)
    disk = zero.copy()
    cv2.circle(disk, (32, 32), 25, (100, 100, 100), -1)
    hole = disk.copy()
    cv2.circle(hole, (32, 32), 8, (0, 0, 0), -1)
    separate = zero.copy()
    cv2.circle(separate, (15, 32), 10, (100, 100, 100), -1)
    cv2.circle(separate, (49, 32), 10, (100, 100, 100), -1)
    dark_edge = disk.copy()
    dark_edge[:, 45:49] = 0
    gt = np.zeros((n, n), np.uint8)
    gt[26:39, 46:48] = 255
    cases = [('black', zero, np.zeros_like(gt)), ('threshold15', np.full_like(zero, 15), np.zeros_like(gt)),
             ('threshold16', np.full_like(zero, 16), np.zeros_like(gt)),
             ('dark_hole', hole, np.zeros_like(gt)), ('separate_regions', separate, np.zeros_like(gt)),
             ('dark_peripheral_vessel', dark_edge, gt)]
    return cases

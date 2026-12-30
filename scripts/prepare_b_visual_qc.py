"""Create a fixed 16-sample train-only LAB-CLAHE visual QC gallery.

No model, checkpoint, training, test-image access or segmentation score is used.
QC outputs are display artifacts, never a complete preprocessed training dataset.
"""
import argparse
import csv
from functools import lru_cache
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version
from ruamel.yaml import YAML
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from datasets.preprocessing import lab_clahe
from utils.data_provenance import recipe, recipe_args, transform_identity, json_hash
from utils.split_manifest import file_sha256, read_rows, require

SEED = 23
SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
QUALITY_HASH = '2f157101f98ae6d3df834e6055a4c84c2583a4802c2a35f56abe8ee68f152aa9'
# IC/Blur/LC: 1=good, 0=poor. Fixed before viewing transformed images.
SLOTS = [
    ('good_A', '111', 'A'), ('good_D', '111', 'D'),
    ('good_G', '111', 'G'), ('good_N', '111', 'N'),
    ('IC_only_A', '011', 'A'), ('IC_only_D', '011', 'D'), ('IC_only_N', '011', 'N'),
    ('blur_only_A', '101', 'A'), ('blur_only_D', '101', 'D'), ('blur_only_G', '101', 'G'),
    ('IC_blur_A', '001', 'A'), ('IC_blur_D', '001', 'D'),
    ('all_poor_D', '000', 'D'), ('all_poor_G', '000', 'G'),
    ('IC_LC_G', '010', 'G'), ('blur_LC_G', '100', 'G'),
]
PANEL = 512
CROP = 384
GAP = 12
CYAN, ORANGE, MAGENTA, YELLOW = (0, 255, 255), (255, 165, 0), (255, 0, 255), (255, 255, 0)


def save_png(path, array):
    with path.open('xb') as stream:
        Image.fromarray(array).save(stream, format='PNG', compress_level=3)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write('\n')


@lru_cache(maxsize=8)
def font(size):
    for name in ('C:/Windows/Fonts/segoeui.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def select_samples():
    folder = ROOT / 'data/splits/A_raw_seed23_split55'
    require(file_sha256(folder / 'split.json') == SPLIT_HASH, 'Frozen split metadata changed')
    meta = json.loads((folder / 'split.json').read_text(encoding='utf-8'))
    for name in ('train.csv', 'val.csv', 'dataset_order.csv'):
        require(file_sha256(folder / name) == meta['files'][name]['sha256'], f'Frozen manifest changed: {name}')
    fit = [r['file'] for r in read_rows(folder / 'train.csv')]
    val = [r['file'] for r in read_rows(folder / 'val.csv')]
    reference = {r['file']: r for r in read_rows(folder / 'dataset_order.csv')}
    require(len(fit) == len(set(fit)) == 480 and len(val) == len(set(val)) == 120 and
            not set(fit) & set(val) and set(fit) | set(val) == set(reference), 'Invalid fixed partition')
    quality_path = ROOT / 'data/quality.csv'
    require(file_sha256(quality_path) == QUALITY_HASH, 'Quality table differs from the verified source')
    with quality_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['split'] == 'train' and r['file'] in set(fit)]
    require(len(rows) == 480 and len({r['file'] for r in rows}) == 480, 'Train480 quality rows differ')
    selected, used_images, used_masks = [], set(), set()
    for slot, pattern, disease in SLOTS:
        candidates = [r for r in rows if ''.join(r[k] for k in ('IC', 'Blur', 'LC')) == pattern
                      and r['disease'] == disease]
        def rank(row):
            return hashlib.sha256(f'B_QC_v1|seed{SEED}|{slot}|{row["file"]}'.encode('utf-8')).hexdigest()
        candidates.sort(key=lambda row: (rank(row), row['file']))
        chosen = next((r for r in candidates if reference[r['file']]['image_sha256'] not in used_images
                       and reference[r['file']]['mask_sha256'] not in used_masks), None)
        require(chosen is not None, f'No eligible unique train sample for fixed slot: {slot}; no fallback selection')
        ref = reference[chosen['file']]
        used_images.add(ref['image_sha256'])
        used_masks.add(ref['mask_sha256'])
        selected.append({**chosen, 'slot': slot, 'quality_pattern': pattern, 'rank_sha256': rank(chosen),
                         'reference_image_sha256': ref['image_sha256'],
                         'reference_mask_sha256': ref['mask_sha256']})
    require(len(selected) == 16 and {r['quality_pattern'] for r in selected} ==
            {'111', '011', '101', '001', '000', '010', '100'}, 'Fixed coverage failed')
    return selected


def integral(array):
    return cv2.integral(array.astype(np.uint8), sdepth=cv2.CV_32S)


def area_sum(table, x, y, size):
    return int(table[y + size, x + size] - table[y, x + size] - table[y + size, x] + table[y, x])


def choose_rois(bgr, mask):
    # Approximate FOV is display/ROI guidance only; it is never applied to B.
    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)
    contours, _ = cv2.findContours((gray > 15).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fov = np.zeros(mask.shape, np.uint8)
    warnings = []
    if contours:
        cv2.drawContours(fov, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    else:
        warnings.append('No approximate FOV found; ROI fallback requires manual review')
    boundary = cv2.morphologyEx(fov, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    skeleton = skeletonize(mask > 127)
    distance = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    thin = skeleton & (distance <= 2.5) & (fov > 0)
    h, w = mask.shape
    size = min(CROP, h, w)
    xs = sorted(set(range(0, w - size + 1, 128)) | {w - size})
    ys = sorted(set(range(0, h - size + 1, 128)) | {h - size})
    ti, fi, bi = integral(thin), integral(fov), integral(boundary)
    fine_options, edge_options = [], []
    for y in ys:
        for x in xs:
            fraction = area_sum(fi, x, y, size) / (size * size)
            if fraction >= .95:
                fine_options.append((area_sum(ti, x, y, size), -y, -x, x, y))
            if .1 <= fraction <= .9:
                edge_options.append((area_sum(bi, x, y, size), -y, -x, x, y))
    if fine_options and max(fine_options)[0] > 0:
        *_, x, y = max(fine_options)
        fine = (x, y, size, size)
    else:
        fine = ((w - size) // 2, (h - size) // 2, size, size)
        warnings.append('No eligible thin-vessel ROI; fixed center fallback used')
    if edge_options and max(edge_options)[0] > 0:
        *_, x, y = max(edge_options)
        edge = (x, y, size, size)
    else:
        edge = (0, 0, size, size)
        warnings.append('No eligible FOV-boundary ROI; fixed top-left fallback used')
    return fine, edge, boundary, warnings


def crop(image, roi):
    x, y, w, h = roi
    return image[y:y+h, x:x+w].copy()


def contour_overlay(rgb, mask):
    result = rgb.copy()
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, MAGENTA, 1)
    return result


def model_roi(roi, shape):
    h, w = shape
    x, y, cw, ch = roi
    x0, y0 = int(x * PANEL / w), int(y * PANEL / h)
    x1, y1 = max(x0 + 1, int((x + cw) * PANEL / w)), max(y0 + 1, int((y + ch) * PANEL / h))
    return x0, y0, x1 - x0, y1 - y0


def mark_rois(rgb, fine, edge):
    result = rgb.copy()
    for roi, color in ((fine, CYAN), (edge, ORANGE)):
        x, y, w, h = roi
        cv2.rectangle(result, (x, y), (x+w-1, y+h-1), color, 2)
    return result


def panel(image, title, subtitle=''):
    canvas = Image.new('RGB', (PANEL, PANEL + 64), (22, 25, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), title, font=font(21), fill='white')
    draw.text((10, 33), subtitle, font=font(15), fill=(200, 207, 219))
    picture = Image.fromarray(image).convert('RGB')
    require(picture.width <= PANEL and picture.height <= PANEL, 'Unexpected panel dimensions')
    canvas.paste(picture, ((PANEL - picture.width)//2, 64 + (PANEL - picture.height)//2))
    return canvas


def build_board(row, rgb, transformed, mask, fine, edge, boundary):
    raw512 = cv2.resize(rgb, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    b512 = cv2.resize(transformed, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    mask512 = cv2.resize(mask, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    fine512, edge512 = model_roi(fine, mask.shape), model_roi(edge, mask.shape)
    mask_rgb = np.repeat(mask512[..., None], 3, axis=2)
    full = [mark_rois(im, fine512, edge512) for im in (raw512, b512, mask_rgb)]
    boundary_rgb = transformed.copy()
    boundary_rgb[boundary] = YELLOW
    fine_mask = crop(mask, fine)
    native = [crop(rgb, fine), crop(transformed, fine), contour_overlay(crop(transformed, fine), fine_mask)]
    edges = [crop(rgb, edge), crop(transformed, edge), crop(boundary_rgb, edge)]
    pipeline = [crop(raw512, fine512), crop(b512, fine512),
                contour_overlay(crop(b512, fine512), crop(mask512, fine512))]
    pipeline = [cv2.resize(im, (CROP, CROP), interpolation=cv2.INTER_NEAREST) for im in pipeline]
    panels = [
        panel(full[0], 'Original RGB - 512 view', 'Nearest resize; cyan=fine ROI, orange=edge ROI'),
        panel(full[1], 'B: LAB-CLAHE - 512 view', 'clip=2, tile=8; no FOV masking'),
        panel(full[2], 'Ground truth - 512 view', 'Same nearest resize; identical pixel coordinates'),
        panel(native[0], 'Original - native fine detail', f'1:1 pixels; native ROI={fine}'),
        panel(native[1], 'B - native fine detail', 'Same crop; no display contrast enhancement'),
        panel(native[2], 'B + GT contours - native', 'Magenta=GT boundary; inspect unoverlaid views too'),
        panel(edges[0], 'Original - FOV edge', f'1:1 pixels; native ROI={edge}'),
        panel(edges[1], 'B - FOV edge', 'Look for halos, background lift and clipping'),
        panel(edges[2], 'B + approximate FOV boundary', 'Yellow=raw-derived approximation, not a true FOV label'),
        panel(pipeline[0], 'Original - model-scale detail', '512-nearest crop enlarged with nearest; pixel grid'),
        panel(pipeline[1], 'B - model-scale detail', 'Same region and sampling; inspect thin-vessel visibility'),
        panel(pipeline[2], 'B + GT - model-scale detail', 'Magenta=GT contours after the SAME 512 resize'),
    ]
    width, height = PANEL*3 + GAP*4, (PANEL+64)*4 + GAP*5 + 72
    board = Image.new('RGB', (width, height), (12, 15, 22))
    draw = ImageDraw.Draw(board)
    draw.text((GAP, 8), f'{row["file"]} | {row["slot"]} | disease={row["disease"]}', font=font(25), fill='white')
    draw.text((GAP, 41), f'IC/Blur/LC={row["quality_pattern"]} (0=poor) | train480 only | QC ONLY',
              font=font(19), fill=(210, 220, 235))
    for i, picture in enumerate(panels):
        board.paste(picture, (GAP + (i % 3)*(PANEL+GAP), 72 + GAP + (i//3)*(PANEL+64+GAP)))
    return board, raw512, b512, fine512


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/qc/B_lab_clahe_train_seed23_v1')
    args = parser.parse_args()
    out = args.out.resolve()
    allowed = (ROOT / 'artifacts/qc').resolve()
    require(out != allowed and out.is_relative_to(allowed), 'QC output must stay under project artifacts/qc')
    require(not out.exists(), 'QC output already exists; choose a NEW --out, no overwrite is allowed')
    config_path = ROOT / 'configs/frozen/B_lab_clahe.yaml'
    with config_path.open(encoding='utf-8') as stream:
        cfg = YAML(typ='safe').load(stream)
    spec = recipe('lab_clahe')
    require(cfg['preprocessing_id'] == 'lab_clahe' and cfg['preprocessing_spec'] == spec and
            cfg['clahe'] is False and cfg['size'] == PANEL, 'B recipe/size differs; stop without adjusting the protocol')
    selected = select_samples()
    plan = {'version': 'B_QC_v1', 'selection_seed': SEED, 'pool': 'official train / fixed fit480; internal val excluded',
            'ranking': 'sha256(B_QC_v1|seed23|slot|filename), ascending; skip duplicate image or mask hashes',
            'split_sha256': SPLIT_HASH, 'quality_sha256': QUALITY_HASH, 'recipe': spec, 'samples': selected}
    script_hash, config_hash = file_sha256(Path(__file__)), file_sha256(config_path)
    transform = transform_identity()
    raw_root = ROOT / 'data/FIVES/train'
    # Preflight only the 16 selected pairs, before creating any QC directory.
    for row in selected:
        for kind, key in (('Original', 'reference_image_sha256'), ('Ground truth', 'reference_mask_sha256')):
            p = raw_root / kind / row['file']
            require(not p.is_symlink() and p.resolve().is_relative_to(raw_root.resolve()), 'Raw source redirected')
            require(file_sha256(p) == row[key], f'Selected source changed: {p}')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'INCOMPLETE.txt').write_text('QC generation incomplete.\n', encoding='utf-8')
    for directory in ('boards', 'native'):
        (out / directory).mkdir()
    write_json(out / 'selection.json', {**plan, 'selection_sha256': json_hash(plan)})
    with (out / 'selection.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    contact = Image.new('RGB', (512*4, 300*4), (12, 15, 22))
    links, records = [], []
    for i, row in enumerate(selected):
        name, stem = row['file'], Path(row['file']).stem
        original = cv2.imread(str(raw_root / 'Original' / name), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(raw_root / 'Ground truth' / name), cv2.IMREAD_GRAYSCALE)
        require(original is not None and mask is not None and original.shape[:2] == mask.shape,
                f'Image/mask dimensions differ: {name}')
        require(set(np.unique(mask)).issubset({0, 255}), f'Non-binary GT: {name}')
        bgr_b = lab_clahe(original, recipe_args(spec))
        require(bgr_b.shape == original.shape and bgr_b.dtype == original.dtype, 'B changed geometry/dtype')
        rgb, b_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)
        fine, edge, boundary, warnings = choose_rois(original, mask)
        board, raw512, b512, fine512 = build_board(row, rgb, b_rgb, mask, fine, edge, boundary)
        board_path = out / 'boards' / f'{stem}_qc.png'
        with board_path.open('xb') as stream:
            board.save(stream, format='PNG', compress_level=3)
        save_png(out / 'native' / f'{stem}_original_rgb.png', rgb)
        save_png(out / 'native' / f'{stem}_B_lab_clahe.png', b_rgb)
        with (raw_root / 'Ground truth' / name).open('rb') as incoming, (out / 'native' / f'{stem}_GT.png').open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        tile = Image.new('RGB', (512, 300), (22, 25, 32))
        draw = ImageDraw.Draw(tile)
        draw.text((8, 3), f'{i+1:02d} {name} | {row["quality_pattern"]} | {row["slot"]}', font=font(16), fill='white')
        draw.text((8, 25), 'Original RGB                         B: LAB-CLAHE', font=font(15), fill='white')
        for j, image in enumerate((raw512, b512)):
            tile.paste(Image.fromarray(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)), (j*256, 44))
        contact.paste(tile, ((i % 4)*512, (i//4)*300))
        links.append(f'<section><h2>{i+1:02d}. {html.escape(name)} — {row["quality_pattern"]} / {row["disease"]}</h2>'
                     f'<p>{html.escape(row["slot"])}; {html.escape("; ".join(warnings))}</p>'
                     f'<p><a href="native/{stem}_original_rgb.png">Orijinal RGB, tam çözünürlük</a> · '
                     f'<a href="native/{stem}_B_lab_clahe.png">B, tam çözünürlük</a> · '
                     f'<a href="native/{stem}_GT.png">GT maskesi</a> · '
                     f'<a href="boards/{stem}_qc.png">QC panosunu gerçek boyutta aç</a></p>'
                     f'<img loading="lazy" src="boards/{stem}_qc.png" alt="{html.escape(name)} QC karşılaştırması"></section>')
        records.append({'file': name, 'fine_roi_xywh_native': fine, 'edge_roi_xywh_native': edge,
                        'fine_roi_xywh_512': fine512, 'warnings': warnings,
                        'native_shape': list(original.shape), 'board': board_path.relative_to(out).as_posix()})
        print(f'QC {i+1}/16: {name} | IC/Blur/LC={row["quality_pattern"]}', flush=True)
    with (out / 'overview.png').open('xb') as stream:
        contact.save(stream, format='PNG', compress_level=3)
    with (out / 'review.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        fields = ['file', 'quality_pattern', 'color_shift', 'excess_contrast', 'outside_FOV_artifact',
                  'thin_vessel_visibility', 'mask_alignment', 'decision', 'notes']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({'file': r['file'], 'quality_pattern': r['quality_pattern']} for r in selected)
    page = '''<!doctype html><html lang="tr"><meta charset="utf-8"><title>B LAB-CLAHE — train QC</title>
<style>body{background:#0c0f16;color:#e7edf5;font:17px system-ui;margin:24px auto;max-width:1600px;padding:0 20px}
a{color:#8ecbff}img{max-width:100%;height:auto}section{margin:40px 0;border-top:1px solid #475269}li{margin:8px 0}</style>
<h1>B: LAB-CLAHE — sabit 16 train örneği</h1>
<p>clip=2, tile=8. IC/Blur/LC etiketlerinde 0=kötü, 1=iyi. Yalnız split55 train480; validation/test görüntüsü kullanılmadı.
Bu dengelenmiş QC seçimi veri setindeki kalite/hastalık oranlarını temsil eden bir performans örneklemi değildir.</p>
<p>İnce damar ROI'si GT skeleton ve yaklaşık kalınlıkla, FOV kenarı orijinal görüntüden deterministik seçilir;
B sonucu seçimde kullanılmaz. Sarı FOV sınırı yaklaşık görsel rehberdir; gerçek FOV etiketi değildir ve B'ye maske uygulanmaz.</p>
<ul><li>İlk satır: eğitimdeki 512×512 nearest görünümü ve aynı koordinatlardaki GT.</li>
<li>İkinci satır: doğal çözünürlükte ince damar bölgesi, 1:1 piksel; üçüncü panelde magenta GT konturu.</li>
<li>Üçüncü satır: aynı FOV kenarı; halo, siyah zeminin aydınlanması ve kenar artefaktlarını karşılaştırın.</li>
<li>Son satır: 512 görünümündeki aynı damar bölgesinin nearest ile büyütülmüş piksel ızgarası.</li></ul>
<p>Renk kayması, aşırı kontrast/doygunluk, damar–zemin ayrımı, ince damar kaybı/gürültü ve GT hizasını kontrol edin.
Magenta konturlar damarları örtebilir; görünürlüğü önce overlaysiz iki panelden değerlendirin.
Tarayıcı panoyu küçültebilir; ince damar kontrolünde panoyu veya tam çözünürlük dosyasını %100 yakınlıkta açın.</p>
<p><a href="selection.csv">Sabit seçim listesi</a> · <a href="review.csv">Boş değerlendirme tablosu</a></p>
<img src="overview.png" alt="16 orijinal/B çifti genel bakış">
'''
    (out / 'index.html').write_text(page + ''.join(links) + '</html>', encoding='utf-8')
    # Recheck only selected sources; never scan/decode all 600 images.
    for row in selected:
        require(file_sha256(raw_root / 'Original' / row['file']) == row['reference_image_sha256'] and
                file_sha256(raw_root / 'Ground truth' / row['file']) == row['reference_mask_sha256'],
                f'Source changed during QC: {row["file"]}')
    require(file_sha256(Path(__file__)) == script_hash and file_sha256(config_path) == config_hash and
            transform_identity() == transform, 'QC code or recipe changed during generation')
    outputs = {p.relative_to(out).as_posix(): file_sha256(p) for p in sorted(out.rglob('*'))
               if p.is_file() and p.name != 'INCOMPLETE.txt'}
    write_json(out / 'QC_ONLY.json', {'status': 'complete', 'purpose': 'visual QC only; not training data',
               'created_utc': datetime.now(timezone.utc).isoformat(), 'selection_sha256': json_hash(plan),
               'recipe': spec, 'transform': transform, 'script_sha256': script_hash,
               'B_config_sha256': config_hash, 'pillow': pillow_version,
               'roi_rules': {'native_crop': CROP, 'grid_stride': 128, 'approx_FOV_gray_threshold': 15,
                             'thin_skeleton_distance_max': 2.5, 'selection_uses_B_output': False},
               'samples': records, 'output_sha256': outputs})
    (out / 'INCOMPLETE.txt').unlink()
    print(f'B VISUAL QC READY: 16 fixed train samples\nOpen: {out / "index.html"}', flush=True)
    print('Only 16 train image/mask pairs processed. No validation/test images, models or segmentation metrics.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

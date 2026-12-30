"""Audit the fixed HRF cohort without model inference or image previews."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
import stat
import sys
import zipfile

import numpy as np
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'data/external/HRF_v1'
sys.path.insert(0, str(ROOT))
from research.final_eval_v1.common import verify_plan, sha, read, write, fresh


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signature(path):
    with Image.open(path) as source:
        source.load()
        image = source.convert('RGB')
    native = np.asarray(image, dtype=np.uint8)
    native_hash = hashlib.sha256(str(image.size).encode() + native.tobytes()).hexdigest()
    small = image.resize((512, 512), Image.Resampling.NEAREST)
    resized_hash = hashlib.sha256(np.asarray(small).tobytes()).hexdigest()
    gray = np.asarray(image.convert('L').resize((17, 16), Image.Resampling.BILINEAR))
    differences = gray[:, 1:] > gray[:, :-1]
    dhash = int.from_bytes(np.packbits(differences).tobytes(), 'big')
    return dict(file_sha256=sha(path), native_rgb_sha256=native_hash,
                nearest512_rgb_sha256=resized_hash, dhash256=f'{dhash:064x}',
                size=list(image.size))


def binary_mask(path, size):
    with Image.open(path) as source:
        source.load()
        require(source.size == tuple(size), 'Mask/image dimensions differ: ' + str(path))
        require(source.mode in ('1', 'L', 'P', 'RGB'), 'Unexpected mask mode: ' + str(path))
        if source.mode == 'RGB':
            channels = np.asarray(source)
            require(bool(np.all(channels == channels[:, :, :1])), 'Unequal mask channels')
        values = np.asarray(source.convert('L'))
    histogram = np.bincount(values.reshape(-1), minlength=256)
    intermediate = int(histogram[1:255].sum())
    expected = read(HERE / 'AUDIT_RULES_v3.json')['gt_intermediate_pixel_counts']
    allowed = expected.get(path.name, 0) if path.parent.name == 'manual1' else 0
    require(intermediate == allowed and histogram[0] > 0 and histogram[255] > 0,
            'Mask values differ from audited source: ' + str(path))
    diagnostics = dict(intermediate_pixels=intermediate, raw_binary=intermediate == 0,
                       binary_rule='grayscale >127', foreground_pixels=int((values >127).sum()))
    return values > 127, diagnostics


def main():
    rules = read(HERE / 'AUDIT_RULES_v3.json')
    result_path = HERE / 'COHORT_AUDIT.json'
    require(not result_path.exists(), 'Audit already exists. Preserve its version.')
    plan = verify_plan()
    protected = dict(plan['source_files'])
    protected.update(plan['registry_files'])
    for path in (ROOT / 'artifacts/final_evaluation_v1').glob('analysis*/report.json'):
        protected[str(path.resolve())] = sha(path)
    for area in ('prototype_v1', 'integration_v1', 'memory_entry_v1'):
        for path in (HERE.parent / area).rglob('*.py'):
            protected[str(path.resolve())] = sha(path)
    for path in (HERE / 'AUDIT_RULES_v3.json', HERE / 'COHORT_SELECTION.json', Path(__file__)):
        protected[str(path.resolve())] = sha(path)
    write(HERE / 'AUDIT_PROTECTED_BEFORE_v3.json', protected)

    archive = DATA / 'all.zip'
    part = DATA / 'all.zip.part'
    candidate = archive if archive.exists() else part
    require(candidate.is_file(), 'Downloaded archive missing')
    require(candidate.stat().st_size == rules['archive_bytes'], 'Archive byte count differs')
    require(sha(candidate) == rules['archive_sha256'], 'Archive hash differs')
    target = DATA / 'extracted'
    require(target.is_dir(), 'Expected extraction from verified v1 archive')
    members = []
    with zipfile.ZipFile(candidate) as package:
        require(package.testzip() is None, 'Archive CRC failure')
        entries = package.infolist()
        require(sum(entry.file_size for entry in entries) < 2 * 1024**3, 'Archive expansion limit')
        seen = set()
        for entry in entries:
            name = entry.filename
            parts = PurePosixPath(name)
            require(not parts.is_absolute() and '\\' not in name and ':' not in name
                    and all(piece not in ('..', '.') for piece in parts.parts), 'Unsafe member')
            require(name.casefold() not in seen, 'Duplicate archive member')
            seen.add(name.casefold())
            require(not stat.S_ISLNK(entry.external_attr >> 16), 'Symlink member')
            destination = (target / Path(*parts.parts)).resolve()
            require(target.resolve() in destination.parents, 'Member escapes extraction directory')
            if not entry.is_dir():
                require(len(parts.parts) == 2 and parts.parts[0] in ('images', 'manual1', 'mask'),
                        'Unexpected package member')
                members.append((entry, destination))
        require(len(members) == rules['expected_files'], 'Unexpected file count')
        expected = {destination for entry, destination in members}
        actual = {path.resolve() for path in target.rglob('*') if path.is_file()}
        require(actual == expected, 'Extracted archive membership differs')
        for entry, destination in members:
            require(destination.is_file() and destination.stat().st_size == entry.file_size,
                    'Extracted member missing/truncated')
            with package.open(entry) as source:
                expected_sha = hashlib.sha256(source.read()).hexdigest()
            require(sha(destination) == expected_sha, 'Extracted member changed')
    if candidate == part:
        require(not archive.exists(), 'Archive rename would overwrite')
        part.rename(archive)
    require(read(DATA / 'download_receipt.json')['sha256'] == sha(archive), 'Download receipt differs')

    cohort = []
    groups = Counter()
    for image_path in sorted((target / 'images').iterdir()):
        match = re.fullmatch(r'(\d{2})_(dr|g|h)', image_path.stem)
        require(match is not None, 'Unexpected image identifier')
        index, group = match.groups()
        require(1 <= int(index) <= 15, 'Image identifier outside fixed cohort')
        gt_path = target / 'manual1' / (image_path.stem + '.tif')
        fov_path = target / 'mask' / (image_path.stem + '_mask.tif')
        item = signature(image_path)
        gt, gt_unique = binary_mask(gt_path, item['size'])
        fov, fov_unique = binary_mask(fov_path, item['size'])
        require(bool(np.any(gt & fov)), 'No vessels inside FOV')
        item.update(id=image_path.stem, disease=group,
                    image=str(image_path.relative_to(ROOT)), gt=str(gt_path.relative_to(ROOT)),
                    fov=str(fov_path.relative_to(ROOT)), gt_sha256=sha(gt_path),
                    fov_sha256=sha(fov_path), gt_values=gt_unique, fov_values=fov_unique,
                    gt_pixels=int(gt.sum()), fov_pixels=int(fov.sum()),
                    gt_outside_fov_pixels=int((gt & ~fov).sum()))
        cohort.append(item)
        groups[group] += 1
    require(len(cohort) == 45 and dict(groups) == rules['expected_groups'], 'Cohort groups differ')
    require(len({row['id'] for row in cohort}) == 45, 'Duplicate cohort identifier')
    require(len(list((target / 'manual1').iterdir())) == 45
            and len(list((target / 'mask').iterdir())) == 45, 'Unpaired mask')
    print('HRF 45 aligned pairs decoded. Screening against all800 FIVES images.', flush=True)

    reference = []
    for partition, expected in (('train', 600), ('test', 200)):
        images = sorted((ROOT / 'data/FIVES' / partition / 'Original').glob('*.png'))
        require(len(images) == expected, 'Unexpected FIVES reference count')
        for image_path in images:
            item = signature(image_path)
            item.update(dataset='FIVES', split=partition, file=image_path.name)
            reference.append(item)
    write(HERE / 'FIVES_DUPLICATE_REFERENCE.json', reference)
    exact = []
    nearby = []
    keys = ('file_sha256', 'native_rgb_sha256', 'nearest512_rgb_sha256')
    threshold = rules['near_duplicate_screen']['candidate_max_hamming']
    for index, row in enumerate(cohort):
        for other in reference + cohort[:index]:
            name = other.get('id', other.get('split', '') + '/' + other.get('file', ''))
            matched = [key for key in keys if row[key] == other[key]]
            if matched:
                exact.append(dict(hrf=row['id'], other=name, matched=matched))
            distance = (int(row['dhash256'], 16) ^ int(other['dhash256'], 16)).bit_count()
            if distance <= threshold:
                nearby.append(dict(hrf=row['id'], other=name, hamming=distance))
    write(HERE / 'COHORT_MANIFEST.json', dict(dataset='HRF', images=cohort, groups=dict(groups),
          archive_sha256=sha(archive), audit_rules_sha256=sha(HERE / 'AUDIT_RULES_v3.json')))
    fresh(protected)
    verify_plan()
    audit = dict(status='PASS' if not exact and not nearby else 'BLOCKED_DUPLICATE_REVIEW',
                 created_utc=datetime.now(timezone.utc).isoformat(),
                 images=45, vessel_masks=45, fov_masks=45, groups=dict(groups),
                 dimensions=sorted({tuple(row['size']) for row in cohort}),
                 mask_alignment='PASS', thresholded_masks='PASS', source_GT_intermediate_pixel_counts=rules['gt_intermediate_pixel_counts'], archive_crc='PASS',
                 fives_reference_images=len(reference), exact_candidates=exact, near_candidates=nearby,
                 near_threshold_hamming=threshold,
                 duplicate_screen_limit='Hash screening cannot exclude transformed images or shared patients.',
                 gt_outside_fov_total=sum(row['gt_outside_fov_pixels'] for row in cohort),
                 manifest_sha256=sha(HERE / 'COHORT_MANIFEST.json'),
                 reference_sha256=sha(HERE / 'FIVES_DUPLICATE_REFERENCE.json'),
                 protected_inputs='PASS', model_inference=False,
                 software=dict(pillow=pillow_version, numpy=np.__version__))
    write(result_path, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

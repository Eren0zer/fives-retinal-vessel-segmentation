"""Explicit, split-specific preprocessing with verified content manifests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from datasets.preprocessing import ARMS
from utils.data_provenance import (SCHEMA, PARAMETERS, recipe, recipe_args,
                                  validate_recipe, transform_identity, json_hash)
from utils.split_manifest import file_sha256, manifest_indices, require, read_rows

FROZEN_SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'


def process_one(job):
    source, destination, name, spec, transform = job
    require(transform_identity() == transform, 'Worker preprocessing code/dependency version differs')
    image_path = source / 'Original' / name
    mask_path = source / 'Ground truth' / name
    before_image, before_mask = file_sha256(image_path), file_sha256(mask_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    require(image is not None, f'Unreadable image: {image_path}')
    output = ARMS[spec['method']](image, recipe_args(spec))
    require(output.shape == image.shape and output.dtype == image.dtype, 'Transform changed image shape/dtype')
    ok, encoded = cv2.imencode('.png', output, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    require(ok, f'PNG encoding failed: {name}')
    image_out = destination / 'Original' / name
    mask_out = destination / 'Ground truth' / name
    with image_out.open('xb') as stream:
        stream.write(encoded.tobytes())
    # Separate copy: editing an offline mask must not modify the raw dataset.
    with mask_path.open('rb') as incoming, mask_out.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    require(file_sha256(image_path) == before_image and file_sha256(mask_path) == before_mask,
            f'Raw source changed during preprocessing: {name}')
    require(transform_identity() == transform, 'Preprocessing code changed during worker execution')
    mask_hash = file_sha256(mask_out)
    require(mask_hash == before_mask, f'Mask copy mismatch: {name}')
    return name, {'raw_image_sha256': before_image, 'raw_mask_sha256': before_mask,
                  'image_sha256': file_sha256(image_out), 'mask_sha256': mask_hash,
                  'shape': list(output.shape)}


def preprocess_dataset(source_root, destination_root, split, spec, *, workers=2,
                       limit=0, expected_count, reference_cfg=None):
    """Create a NEW split directory; never reuse, repair, or overwrite old PNGs."""
    source_root, destination_root = Path(source_root).resolve(), Path(destination_root).resolve()
    require(split in ('train', 'test'), 'Choose one explicit train/test split')
    validate_recipe(spec)
    require(spec['method'] in ARMS, 'An offline transform is required')
    require(type(workers) is int and workers >= 0 and type(limit) is int and limit >= 0,
            'Invalid workers or preview limit')
    require(not destination_root.is_relative_to(source_root) and not source_root.is_relative_to(destination_root),
            'Source and destination roots must be separate, without ancestor overlap')
    require(not destination_root.is_relative_to((ROOT / 'runs').resolve()) and
            not destination_root.is_relative_to((ROOT / 'backups').resolve()) and
            not destination_root.is_relative_to((ROOT / 'data/splits').resolve()) and
            not destination_root.is_relative_to((ROOT / 'data/FIVES').resolve()),
            'Preprocessing cannot write into raw data, split, run or backup records')
    source, destination = source_root / split, destination_root / split
    require(not destination.exists(), f'Destination split exists; refusing stale output or overwrite: {destination}')
    transform = transform_identity()
    writer_hash = file_sha256(Path(__file__))
    images = sorted((source / 'Original').glob('*.png'))
    masks = sorted((source / 'Ground truth').glob('*.png'))
    names = [p.name for p in images]
    require(len(names) == expected_count and expected_count > 0, 'Unexpected source image count')
    require(names == [p.name for p in masks], 'Raw image/mask filenames differ')
    require(limit <= len(names), 'Preview limit exceeds source count')
    require(all(not p.is_symlink() and p.resolve().is_relative_to(source_root) for p in images + masks),
            'Raw source symlink or path escape is unsupported')
    order_hash = None
    reference_rows = None
    if split == 'train':
        require(reference_cfg is not None, 'Training preprocessing requires the pinned split55 manifest')
        manifest_indices([str(p) for p in images], [str(p) for p in masks], reference_cfg)
        order_hash = file_sha256(Path(reference_cfg['split_manifest']) / 'dataset_order.csv')
        reference_rows = {row['file']: row for row in read_rows(Path(reference_cfg['split_manifest']) / 'dataset_order.csv')}
    other = destination_root / ('test' if split == 'train' else 'train') / 'preprocessing.json'
    if other.exists():
        previous = json.loads(other.read_text(encoding='utf-8'))
        require(previous['recipe'] == spec and previous['transform'] == transform,
                'Train/test preprocessing recipe or version mismatch; use a separate destination')
    selected = names[:limit] if limit else names
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    marker = destination / 'INCOMPLETE.txt'
    marker.write_text('Do not use until preprocessing.json is verified and this marker is removed.\n', encoding='utf-8')
    (destination / 'Original').mkdir()
    (destination / 'Ground truth').mkdir()
    jobs = [(source, destination, name, spec, transform) for name in selected]
    results = {}
    def collect(iterator):
        for i, (name, record) in enumerate(iterator, 1):
            results[name] = record
            if i % 50 == 0 or i == len(jobs):
                print(f'Preprocessed {i}/{len(jobs)} ({split})', flush=True)
    if workers == 0:
        collect(map(process_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(process_one, jobs, chunksize=4))
    require(set(results) == set(selected), 'Incomplete preprocessing result list')
    require(sorted(p.name for p in (destination / 'Original').glob('*.png')) == selected and
            sorted(p.name for p in (destination / 'Ground truth').glob('*.png')) == selected,
            'Output filename set differs')
    for name, record in results.items():
        if reference_rows is not None:
            require(record['raw_image_sha256'] == reference_rows[name]['image_sha256'] and
                    record['raw_mask_sha256'] == reference_rows[name]['mask_sha256'],
                    f'Raw source differs from frozen A dataset during preprocessing: {name}')
        require(file_sha256(destination / 'Original' / name) == record['image_sha256'] and
                file_sha256(destination / 'Ground truth' / name) == record['mask_sha256'],
                f'Output changed before publication: {name}')
    require(transform_identity() == transform and file_sha256(Path(__file__)) == writer_hash,
            'Preprocessing code changed before publication')
    if reference_rows is not None:
        require(file_sha256(Path(reference_cfg['split_manifest']) / 'dataset_order.csv') == order_hash,
                'Frozen source reference changed during preprocessing')
    metadata = {'schema_version': SCHEMA, 'status': 'verified', 'complete': limit == 0,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'split': split,
                'source_root': str(source_root), 'recipe': spec, 'recipe_sha256': json_hash(spec),
                'transform': transform, 'source_count': len(names),
                'selected_count': len(selected), 'reference_dataset_order_sha256': order_hash,
                'reference_split_sha256': reference_cfg['split_manifest_sha256'] if reference_cfg else None,
                'files': results, 'writer_code_sha256': writer_hash,
                'mask_policy': 'Independent byte-identical copies; no hardlinks to raw data'}
    path = destination / 'preprocessing.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    marker.unlink()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=sorted(ARMS))
    parser.add_argument('--split', required=True, choices=['train', 'test'])
    parser.add_argument('--src', type=Path, default=ROOT / 'data/FIVES')
    parser.add_argument('--dst', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='Preview only; cannot be used for training')
    parser.add_argument('--split-manifest', type=Path, default=ROOT / 'data/splits/A_raw_seed23_split55')
    parser.add_argument('--split-manifest-sha256', default=FROZEN_SPLIT_HASH)
    for option, kind in [('clip', float), ('tile', int), ('sigma', float), ('bg-size', int),
                         ('gamma', float), ('fov-thresh', int)]:
        parser.add_argument('--' + option, type=kind, default=None)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('CLI workers must be at least 1; workers=0 is reserved for in-process synthetic tests')
    if args.limit and args.dst is None:
        parser.error('Preview requires an explicit separate --dst directory')
    parameters = {key: getattr(args, key) for key in ('clip', 'tile', 'sigma', 'bg_size', 'gamma', 'fov_thresh')
                  if getattr(args, key) is not None}
    spec = recipe(args.arm, **parameters)
    destination = (args.dst or args.src.with_name(args.src.name + '_' + args.arm)).resolve()
    require(destination.is_relative_to((ROOT / 'data').resolve()), 'CLI output must stay inside project data')
    require(not destination.is_relative_to((ROOT / 'data/FIVES').resolve()), 'Raw FIVES data is protected')
    reference = None
    if args.split == 'train':
        reference = {'split_manifest': str(args.split_manifest.resolve()),
                     'split_manifest_sha256': args.split_manifest_sha256,
                     'random_seed': 55, 'preprocessing_id': 'raw', 'clahe': False}
    path = preprocess_dataset(args.src, destination, args.split, spec, workers=args.workers,
                              limit=args.limit, expected_count=600 if args.split == 'train' else 200,
                              reference_cfg=reference)
    print('PREPROCESSING VERIFIED' + (' (PREVIEW ONLY)' if args.limit else ''), flush=True)
    print(f'Manifest: {path}\nSHA256: {file_sha256(path)}', flush=True)
    print('No training, prediction, or model performance evaluation was run.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        print('No stale outputs were adopted; any incomplete new output is retained for inspection.', file=sys.stderr)
        sys.exit(1)

"""Fit-only label contract. Metadata reads only; never opens image or mask pixels."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import math

QUALITY_SHA = '2f157101f98ae6d3df834e6055a4c84c2583a4802c2a35f56abe8ee68f152aa9'
SPLIT_SHA = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
ATTRIBUTES = ('IC', 'Blur', 'LC')

@dataclass(frozen=True)
class QualityContract:
    fit_names: tuple
    val_names: tuple
    defects: dict
    good_counts: tuple
    bad_counts: tuple
    priors: tuple
    positive_weights: tuple

    def target(self, file, partition):
        if partition not in ('fit', 'val'):
            raise ValueError('Only frozen fit/val membership is supported')
        allowed = self.fit_names if partition == 'fit' else self.val_names
        if file not in allowed:
            raise ValueError('File outside requested partition')
        return self.defects[file]

def _names(values):
    names = tuple(values)
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate partition')
    for name in names:
        if not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Unsafe filename')
    return names

def derive_contract(rows, fit_names, val_names, *, expected_counts=(480, 120)):
    fit_names, val_names = _names(fit_names), _names(val_names)
    if (len(fit_names), len(val_names)) != expected_counts or set(fit_names) & set(val_names):
        raise ValueError('Partition size or overlap mismatch')
    # A basename is NOT unique across official splits. Filter before joining.
    train = {}
    for row in rows:
        if row.get('split') != 'train':
            continue
        name = row['file']
        _names([name])
        if name in train:
            raise ValueError('Duplicate official-train metadata key')
        bits = tuple(row.get(key) for key in ATTRIBUTES)
        if any(str(bit) not in ('0', '1') for bit in bits):
            raise ValueError('Invalid quality bit')
        train[name] = tuple(1-int(bit) for bit in bits)
    if set(train) != set(fit_names) | set(val_names):
        raise ValueError('Metadata coverage differs from frozen partitions')
    bad = tuple(sum(train[n][i] for n in fit_names) for i in range(3))
    good = tuple(len(fit_names)-v for v in bad)
    if any(v == 0 for v in bad) or any(v == 0 for v in good):
        raise ValueError('Fit attribute missing a class; weights undefined')
    return QualityContract(fit_names, val_names, train, good, bad,
        tuple(v/len(fit_names) for v in bad),
        tuple(math.sqrt(g/b) for g,b in zip(good,bad)))

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _rows(path, header=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if header is not None and reader.fieldnames != header:
            raise ValueError('Unexpected manifest header')
        return list(reader)

def load_frozen_contract(root):
    root = Path(root).resolve()
    quality = root/'data/quality.csv'
    directory = root/'data/splits/A_raw_seed23_split55'
    if _sha(quality) != QUALITY_SHA or _sha(directory/'split.json') != SPLIT_SHA:
        raise ValueError('Pinned quality/split metadata changed')
    meta = json.loads((directory/'split.json').read_text(encoding='utf-8'))
    if meta['split_seed'] != 55:
        raise ValueError('Unexpected split seed')
    for name in ('train.csv', 'val.csv'):
        if _sha(directory/name) != meta['files'][name]['sha256']:
            raise ValueError('Manifest member hash mismatch')
    return derive_contract(_rows(quality),
        [r['file'] for r in _rows(directory/'train.csv', ['file'])],
        [r['file'] for r in _rows(directory/'val.csv', ['file'])])

"""Read-only final integrity check against the first verified A backup."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/A_raw/seed23'
SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'
EXPECTED = {
    'checkpoint-best.pth': 'ec0ef1c1dc99296f996d8d1813d83c8758e6d337f92c6c099d7674f5fef12bad',
    'checkpoint-epoch70.pth': 'af93baf3417a58ac6852841f9016291ff6486bfa390f597e043a92fbcab14127',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup-report', type=Path, required=True)
    args = parser.parse_args()
    split_path = ROOT / 'data/splits/A_raw_seed23_split55/split.json'
    require(digest(split_path) == SPLIT_HASH, 'Frozen split metadata changed')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    report_path = args.backup_report.resolve()
    require(report_path == Path(split['backup_report']).resolve() and
            digest(report_path) == split['backup_report_sha256'], 'Original backup report changed or differs')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    require(report['status'] == 'verified' and Path(report['source_run']).resolve() == RUN.resolve(),
            'Backup report does not describe the protected A run')
    require(not (report_path.parent / 'INCOMPLETE.txt').exists(), 'Backup is marked incomplete')
    current = {p.relative_to(RUN).as_posix(): p for p in RUN.rglob('*') if p.is_file()}
    require(set(current) == set(report['source_files']), 'Original run file list changed')
    for name, expected in report['source_files'].items():
        source = current[name]
        require(not source.is_symlink() and source.resolve().is_relative_to(RUN.resolve()), 'Source path redirected')
        before = source.stat()
        require(digest(source) == expected['sha256'] and before.st_size == expected['bytes'] and
                before.st_mtime_ns == expected['mtime_ns'], f'Original file changed: {name}')
        after = source.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'File changed during check')
        copy = report_path.parent / 'run_original' / name
        require(copy.is_file() and digest(copy) == expected['sha256'], f'Backup copy missing/changed: {name}')
    for filename, expected in EXPECTED.items():
        require(digest(RUN / 'FIVES/CE_DiceLoss' / filename) == expected, f'Known checkpoint hash changed: {filename}')
    config = ROOT / 'configs/A_raw.yaml'
    require(digest(config) == report['current_yaml']['fingerprint']['sha256'], 'Original observed A_raw.yaml changed')
    require(digest(report_path.parent / 'current_config_A_raw_OBSERVED.yaml') ==
            report['current_yaml']['fingerprint']['sha256'], 'Original YAML backup changed')
    print('PROTECTED A VERIFIED: checkpoint hashes, config, metrics, logs and backup copies unchanged.', flush=True)
    print('Historical checkpoint config remains split55/seed23; best epoch68 and final epoch70.', flush=True)
    print('Read-only check only; no training, prediction, test metrics or additional backup was produced.', flush=True)


if __name__ == '__main__':
    main()

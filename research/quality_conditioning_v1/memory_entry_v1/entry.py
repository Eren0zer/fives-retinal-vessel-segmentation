"""A lightweight Windows-spawn entry point with source-bound pilot configuration."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def entry_sources():
    directory = Path(__file__).resolve().parent
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.glob('*.py'))}


def verify_entry(cfg):
    if cfg['quality'].get('worker_entry') != 'minimal_windows_spawn_v1':
        raise ValueError('Expected minimal Windows worker entry')
    if cfg['quality'].get('worker_entry_sources') != entry_sources():
        raise ValueError('Worker entry source identity changed')


def prepare(arm, seed, destination, output):
    from research.quality_conditioning_v1.integration_v1.contract import pilot_configuration
    path = Path(output).resolve()
    allowed = ROOT / 'research/quality_conditioning_v1/memory_entry_v1'
    if not path.is_relative_to(allowed) or path.exists():
        raise ValueError('Expected a new prepared configuration in memory_entry_v1')
    cfg = pilot_configuration(arm, seed, destination)
    cfg['quality']['worker_entry'] = 'minimal_windows_spawn_v1'
    cfg['quality']['worker_entry_sources'] = entry_sources()
    with path.open('x', encoding='utf-8') as stream:
        json.dump(cfg, stream, indent=2, ensure_ascii=False)
    return cfg


def execute(cfg):
    verify_entry(cfg)
    # Import training libraries only in the parent execution path.
    from research.quality_conditioning_v1.integration_v1.pilot import execute_pilot
    result = execute_pilot(cfg)
    verify_entry(cfg)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', choices=('A2', 'QH', 'QC', 'QP'))
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--destination')
    parser.add_argument('--output')
    parser.add_argument('--config')
    parser.add_argument('--execute-pilot', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        if args.config or args.execute_pilot or not args.destination or not args.output:
            parser.error('Preparation requires destination/output')
        prepare(args.prepare, args.seed, args.destination, args.output)
        print(json.dumps({'prepared': args.output, 'stage': 'preparation'}))
        return
    if not args.config or not args.execute_pilot:
        parser.error('Execution requires explicit --execute-pilot and --config')
    from munch import Munch
    with Path(args.config).open(encoding='utf-8') as stream:
        cfg = Munch.fromDict(json.load(stream))
    print(json.dumps(execute(cfg)))


if __name__ == '__main__':
    main()

"""Training only. Test prediction and evaluation are separate explicit commands."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from utils.run_safety import check_training_request


def plan_runs(configs_dir, runs_dir, arms, seeds):
    plans, seen = [], set()
    for arm in arms:
        if arm not in {'A_raw', 'B_lab_clahe', 'C_green_clahe', 'D_illum_gamma', 'E_quality_aware'}:
            raise ValueError(f'Unknown training arm: {arm}')
        config_path = Path(configs_dir).resolve() / f'{arm}.yaml'
        with config_path.open(encoding='utf-8') as stream:
            base = YAML(typ='safe').load(stream)
        for seed in seeds:
            cfg = copy.deepcopy(base)
            cfg['seed'] = seed
            cfg['save_dir'] = str(Path(runs_dir).resolve() / arm / f'seed{seed}')
            run_dir = check_training_request(cfg)
            if run_dir in seen:
                raise ValueError(f'Duplicate requested run: {run_dir}')
            seen.add(run_dir)
            plans.append({'config': config_path, 'seed': seed, 'run_dir': run_dir})
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--configs', type=Path, default=ROOT / 'configs/frozen')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    # Preflight the whole request before any subprocess or filesystem write.
    plans = plan_runs(args.configs, args.runs, args.arms, args.seeds)
    for plan in plans:
        cmd = [sys.executable, '-B', str(ROOT / 'scripts/run_pilot.py'),
               '--config', str(plan['config']), '--seed', str(plan['seed']),
               '--save-dir', str(plan['run_dir'])]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=str(ROOT))
    print('TRAIN-ONLY: no test prediction, test metrics, or TTA invoked.', flush=True)


if __name__ == '__main__':
    main()

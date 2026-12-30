import argparse
import json
import os
import sys
import time
import uuid

import torch
from munch import Munch as Bunch
from ruamel.yaml import safe_load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "benchmark")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="Explicit model seed override")
    ap.add_argument("--save-dir", help="New, nonexistent run directory")
    ap.add_argument("--resume", help="Committed resume.json; legacy checkpoints are not resumable")
    args = ap.parse_args()
    config = os.path.abspath(args.config)
    resume = os.path.abspath(args.resume) if args.resume else None
    if resume and (args.seed is not None or args.save_dir is not None):
        ap.error('--resume cannot be combined with --seed or --save-dir overrides')

    os.chdir(BENCH)
    sys.path.insert(0, BENCH)
    import train_baseline

    with open(config, encoding="utf-8") as f:
        CFG = Bunch(safe_load(f))
    if args.seed is not None:
        CFG.seed = args.seed
    if args.save_dir is not None:
        CFG.save_dir = os.path.abspath(args.save_dir)
    from utils.run_safety import check_training_request
    check_training_request(CFG, resume=resume)

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    session = train_baseline.main(CFG, resume=resume)
    total = time.time() - t0

    summary = {
        "config": config,
        "epochs": CFG.epochs,
        "total_seconds": round(total, 1),
        "seconds_per_epoch": round(total / CFG.epochs, 1),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "torch": torch.__version__,
        "max_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None,
        "max_reserved_GB": round(torch.cuda.max_memory_reserved() / 1e9, 3) if cuda else None,
        "optimizer_step_totals": session['optimizer_step_totals'],
    }
    if resume:
        summary.update(session)
        summary['resumed_from'] = resume
        summary['timing_scope'] = 'This resumed session only; no historical training time reconstructed'
        summary['seconds_per_epoch'] = round(total / session['session_epochs'], 1)
    os.makedirs(CFG.save_dir, exist_ok=True)
    name = f'resume_session_{uuid.uuid4().hex}.json' if resume else 'pilot_summary.json'
    with open(os.path.join(CFG.save_dir, name), "x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

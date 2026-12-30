"""Print a small, copyable summary of the one-run RTX 4050 pilot."""

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "pilot_A_4050")
    args = parser.parse_args()
    run = args.run.resolve()
    summary_path = run / "pilot_summary.json"
    metrics_path = run / "val_metrics.csv"
    if not summary_path.is_file() or not metrics_path.is_file():
        raise SystemExit(f"Pilot results are incomplete. Expected {summary_path} and {metrics_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with metrics_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    valid = [r for r in rows if math.isfinite(float(r["F1"]))]
    if not valid:
        raise SystemExit("Pilot finished, but validation F1 was not finite. Share the training log")
    best = max(valid, key=lambda r: float(r["F1"]))

    print("=== FIVES PILOT (do not report as final scientific result) ===")
    print(f"GPU: {summary['device']}")
    print(f"Torch: {summary['torch']}")
    print(f"Epochs: {summary['epochs']}")
    print(f"Seconds/epoch: {summary['seconds_per_epoch']}")
    print(f"Total minutes: {summary['total_seconds'] / 60:.1f}")
    print(f"Peak allocated VRAM (GB): {summary['max_allocated_GB']}")
    print(f"Peak reserved VRAM (GB): {summary['max_reserved_GB']}")
    print(f"Best validation F1/Dice: {float(best['F1']):.4f} at epoch {best['epoch']}")
    print(f"Last validation F1/Dice: {float(valid[-1]['F1']):.4f} at epoch {valid[-1]['epoch']}")
    print(f"Epoch rows: {len(rows)}")


if __name__ == "__main__":
    main()

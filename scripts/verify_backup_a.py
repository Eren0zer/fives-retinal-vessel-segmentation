"""Verify and back up the completed A run without writing to its source files.

This tool does not construct a model, train, infer, evaluate segmentation, or
invent missing resume state. Run only with the user's explicit authorization.
Checkpoint deserialization is limited to the two known local files after their
SHA-256 hashes match the recorded audit values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "A_raw" / "seed23"
CONFIG = ROOT / "configs" / "A_raw.yaml"
CHECKPOINTS = {
    "FIVES/CE_DiceLoss/checkpoint-best.pth": {
        "sha256": "ec0ef1c1dc99296f996d8d1813d83c8758e6d337f92c6c099d7674f5fef12bad",
        "bytes": 293538094,
        "epoch": 68,
    },
    "FIVES/CE_DiceLoss/checkpoint-epoch70.pth": {
        "sha256": "af93baf3417a58ac6852841f9016291ff6486bfa390f597e043a92fbcab14127",
        "bytes": 293540200,
        "epoch": 70,
    },
}
EXPECTED_CONFIG = {
    "model": {"type": "Unet", "args": {}},
    "loss": {"type": "CE_DiceLoss", "args": {}},
    "dataset": {"type": "FIVES", "path": "../data/FIVES", "args": {}},
    "optimizer": {"type": "Adam", "args": {"lr": 1e-4, "weight_decay": 1e-5}},
    "lr_scheduler": {"type": "CosineAnnealingLR", "args": {"T_max": 70}},
    "size": 512,
    "batch_size": 4,
    "random_seed": 55,
    "seed": 23,
    "seeds": [23, 42, 7],
    "num_workers": 2,
    "epochs": 70,
    "save_dir": "../runs/A_raw/seed23/",
    "val_per_epochs": 1,
    "save_period": 70,
    "clahe": False,
    "tensorboard": True,
    "threshold": 0.5,
    "threshold_low": 0.3,
    "DTI": False,
    "amp": True,
    "tta": False,
    "CCC": False,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported config value: {type(value).__name__}")


def differences(left, right, prefix=""):
    result = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            name = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                result.append({"field": name, "checkpoint": left.get(key),
                               "current_yaml": right.get(key), "missing_key": True})
            else:
                result.extend(differences(left[key], right[key], name))
    elif left != right:
        result.append({"field": prefix, "checkpoint": left, "current_yaml": right})
    return result


def run_files():
    require(RUN.is_dir(), f"Run directory missing: {RUN}")
    require(not RUN.is_symlink(), f"Symlink run directory is not supported: {RUN}")
    files = {}
    for directory, dirs, names in os.walk(RUN, followlinks=False):
        base = Path(directory)
        for name in dirs + names:
            path = base / name
            require(not path.is_symlink(), f"Symlink is not supported: {path}")
            require(path.resolve().is_relative_to(RUN.resolve()), f"Path escapes run: {path}")
        for name in names:
            path = base / name
            require(path.is_file(), f"Not a regular file: {path}")
            files[path.relative_to(RUN).as_posix()] = path
    return dict(sorted(files.items()))


def fingerprint(path):
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Source changed while being read: {path}")
    return {"bytes": after.st_size, "mtime_ns": after.st_mtime_ns, "sha256": digest}


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_records(files):
    for name in ("val_metrics.csv", "pilot_summary.json"):
        require(name in files, f"Required run record missing: {name}")
    require(any(name.startswith("events.out.tfevents.") for name in
                (Path(key).name for key in files)), "TensorBoard event log missing")
    with files["val_metrics.csv"].open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    require([int(row["epoch"]) for row in rows] == list(range(1, 71)),
            "Metrics must contain exactly epochs 1..70, in order")
    scores = [float(row["F1"]) for row in rows]
    require(all(math.isfinite(score) for score in scores), "Non-finite F1 in metrics")
    best = max(rows, key=lambda row: float(row["F1"]))
    require(int(best["epoch"]) == 68 and math.isclose(float(best["F1"]), .9212, abs_tol=1e-12),
            f"Unexpected best metric record: {best}")
    require(math.isclose(scores[-1], .9210, abs_tol=1e-12), "Unexpected final F1")
    summary = json.loads(files["pilot_summary.json"].read_text(encoding="utf-8"))
    require(summary["epochs"] == 70, "Summary does not describe 70 epochs")
    return {"rows": len(rows), "best_record": best, "last_record": rows[-1],
            "original_summary": summary,
            "note": "Existing validation records only; no model performance was computed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path,
                        help="New, nonexistent directory inside this project's backups directory")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_root = (ROOT / "backups").resolve()
    target = (args.backup_dir or backup_root / f"A_raw_seed23_{stamp}_{uuid.uuid4().hex[:8]}").resolve()
    require(target.is_relative_to(backup_root) and target != backup_root,
            f"Backup destination must be a new child of {backup_root}")
    require(not target.exists(), f"Backup destination already exists: {target}")
    require(not backup_root.is_relative_to(RUN.resolve()), "Backup cannot be inside source run")
    require(CONFIG.is_file() and not CONFIG.is_symlink(), f"Config missing or symlink: {CONFIG}")

    print("Read-only source verification starting...", flush=True)
    files = run_files()
    inventory = {name: fingerprint(path) for name, path in files.items()}
    config_fingerprint = fingerprint(CONFIG)
    for name, expected in CHECKPOINTS.items():
        require(name in inventory, f"Checkpoint missing: {name}")
        for field in ("sha256", "bytes"):
            require(inventory[name][field] == expected[field],
                    f"Checkpoint {field} mismatch: {name}; STOP, do not replace the source")
        print(f"SHA256 OK {Path(name).name}: {expected['sha256']}", flush=True)

    # These are trusted local pickle-based checkpoints, authenticated above.
    import torch
    from ruamel.yaml import YAML

    checkpoint_reports = {}
    for name, expected in CHECKPOINTS.items():
        state = torch.load(files[name], map_location="cpu", weights_only=False)
        require(state.get("epoch") == expected["epoch"], f"Unexpected epoch: {name}")
        require(state.get("arch") == "Unet", f"Unexpected architecture: {name}")
        require(bool(state.get("state_dict")) and bool(state.get("optimizer")),
                f"Model or optimizer state missing: {name}")
        config = plain(state["config"])
        require(config == EXPECTED_CONFIG,
                f"Recorded training config mismatch: {name}: {differences(EXPECTED_CONFIG, config)}")
        checkpoint_reports[name] = {
            "epoch": state["epoch"], "arch": state["arch"],
            "original_keys": sorted(state), "original_config": config,
            "exact_resume_supported": False,
            "resume_note": "Legacy checkpoint: scheduler/scaler/RNG/sampler/best metric state "
                           "was not saved. No missing state has been reconstructed or inserted.",
        }
        print(f"CHECKPOINT CONFIG OK epoch={state['epoch']} split=55 seed=23", flush=True)
        del state
    records = verify_records(files)
    with CONFIG.open(encoding="utf-8") as stream:
        current_config = plain(YAML(typ="safe").load(stream))
    config_diff = differences(EXPECTED_CONFIG, current_config)
    print("Existing records OK: 70 epochs; best recorded F1=0.9212 at epoch 68", flush=True)
    print("Current YAML differences (observation only; source will not be changed):", flush=True)
    print(json.dumps(config_diff, ensure_ascii=False, indent=2), flush=True)

    # No backup directory is created until every prerequisite above passes.
    target.mkdir(parents=True, exist_ok=False)
    incomplete = target / "INCOMPLETE.txt"
    incomplete.write_text("Backup is incomplete until VERIFIED.json exists and this marker is removed.\n",
                          encoding="utf-8")
    print(f"Copying into NEW backup directory: {target}", flush=True)
    for name, source in files.items():
        dest = target / "run_original" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, dest.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=4 * 1024 * 1024)
        shutil.copystat(source, dest)
        require(dest.stat().st_size == inventory[name]["bytes"] and
                sha256(dest) == inventory[name]["sha256"], f"Backup copy mismatch: {name}")
    snapshot = target / "current_config_A_raw_OBSERVED.yaml"
    with CONFIG.open("rb") as incoming, snapshot.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    require(sha256(snapshot) == config_fingerprint["sha256"], "Config snapshot mismatch")
    require(set(run_files()) == set(files), "Source run file list changed during backup")
    for name, source in files.items():
        require(fingerprint(source) == inventory[name], f"Source changed during backup: {name}")
    require(fingerprint(CONFIG) == config_fingerprint, "Current YAML changed during backup")

    report = {
        "status": "verified", "created_utc": stamp, "source_run": str(RUN),
        "backup_directory": str(target), "source_files": inventory,
        "checkpoints": checkpoint_reports, "existing_records": records,
        "current_yaml": {"source": str(CONFIG), "fingerprint": config_fingerprint,
                         "config": current_config, "differences_from_training": config_diff},
        "scope": "Exact byte copies of every existing run file, plus a separately labelled "
                 "current YAML snapshot. Embedded config is the historical training config. "
                 "No training, inference, test evaluation, or source-file modification.",
    }
    write_json(target / "VERIFIED.json", report)
    incomplete.unlink()
    print("BACKUP VERIFIED: all copies match; all source hashes and modification times unchanged.", flush=True)
    print(f"Report: {target / 'VERIFIED.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        print("Do not proceed. Share this output. Any incomplete backup is retained for inspection; "
              "the tool does not delete or overwrite source records.", file=sys.stderr, flush=True)
        sys.exit(1)

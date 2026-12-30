"""Reconstruct the completed A split; never move, drop, or reassign samples.

Uses only training data. No model is constructed and no segmentation performance
is computed. Historical checkpoints did not store filenames: this reconstruction
is conditional on the current sorted training filenames being the original list.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "FIVES" / "train"
RUN = ROOT / "runs" / "A_raw" / "seed23"
EXPECTED = {
    "checkpoint-best.pth": "ec0ef1c1dc99296f996d8d1813d83c8758e6d337f92c6c099d7674f5fef12bad",
    "checkpoint-epoch70.pth": "af93baf3417a58ac6852841f9016291ff6486bfa390f597e043a92fbcab14127",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"File changed while reading: {path}")
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": after.st_size}


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def duplicate_groups(records, kind):
    by_hash = {}
    for row in records:
        by_hash.setdefault(row[f"{kind}_md5"], []).append(row["file"])
    return sorted(sorted(names) for names in by_hash.values() if len(names) > 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-report", required=True, type=Path)
    args = parser.parse_args()
    backup_report = args.backup_report.resolve()
    require(backup_report.name == "VERIFIED.json" and backup_report.is_file(),
            "A VERIFIED.json backup report is required")
    backup = backup_report.parent
    require(backup.is_relative_to((ROOT / "backups").resolve()), "Backup must be inside project backups")
    require(not (backup / "INCOMPLETE.txt").exists(), "Backup has an incomplete marker")
    report = json.loads(backup_report.read_text(encoding="utf-8"))
    require(report["status"] == "verified" and Path(report["source_run"]).resolve() == RUN.resolve(),
            "Backup report does not describe the completed A run")

    print("Verifying original and backed-up checkpoint hashes...", flush=True)
    for filename, expected in EXPECTED.items():
        relative = f"FIVES/CE_DiceLoss/{filename}"
        require(report["source_files"][relative]["sha256"] == expected, "Backup report hash mismatch")
        for path in (RUN / relative, backup / "run_original" / relative):
            require(digest(path)["sha256"] == expected, f"Checkpoint hash mismatch: {path}")
    import torch
    import numpy as np

    checkpoint = torch.load(backup / "run_original/FIVES/CE_DiceLoss/checkpoint-best.pth",
                            map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    require(checkpoint["epoch"] == 68 and cfg["random_seed"] == 55 and cfg["seed"] == 23,
            "Historical checkpoint epoch or seeds differ")
    require(cfg["epochs"] == 70 and cfg["dataset"]["path"] == "../data/FIVES",
            "Historical epoch budget or dataset path differs")
    del checkpoint

    # Same glob pattern, Python lexicographic sorting, floor and legacy NumPy
    # RandomState shuffle as train_baseline.main / datasets.utils.fives_loader.
    images = sorted(str(p) for p in (DATA / "Original").glob("*.png"))
    masks = sorted(str(p) for p in (DATA / "Ground truth").glob("*.png"))
    names = [Path(path).name for path in images]
    require(len(names) == 600 and len(set(names)) == 600, "Expected exactly 600 unique train filenames")
    require(names == [Path(path).name for path in masks], "Image/mask filename mismatch")
    indices = list(range(len(names)))
    np.random.RandomState(55).shuffle(indices)
    split = int(np.floor(.2 * len(names)))
    train_indices, val_indices = indices[split:], indices[:split]
    train_names = [names[index] for index in train_indices]
    val_names = [names[index] for index in val_indices]
    train_set, val_set = set(train_names), set(val_names)
    require(len(train_names) == 480 and len(val_names) == 120, "Unexpected split sizes")
    require(not train_set & val_set and train_set | val_set == set(names), "Invalid partition")
    # An independent global-RNG reconstruction checks the legacy code sequence.
    saved_rng = np.random.get_state()
    try:
        np.random.seed(55)
        legacy = list(range(len(names)))
        np.random.shuffle(legacy)
    finally:
        np.random.set_state(saved_rng)
    require(legacy == indices, "Legacy shuffle reconstruction mismatch")

    print("Fingerprinting 600 training images and 600 masks; no test images are read...", flush=True)
    records = []
    for index, (image, mask) in enumerate(zip(images, masks)):
        paths = [Path(image), Path(mask)]
        require(all(not p.is_symlink() and p.resolve().is_relative_to(DATA.resolve()) for p in paths),
                f"Symlink or path escape: {names[index]}")
        im, gt = (digest(p) for p in paths)
        records.append({"file": names[index], "original_index": index,
                        "image_sha256": im["sha256"], "mask_sha256": gt["sha256"],
                        "image_md5": im["md5"], "mask_md5": gt["md5"],
                        "image_bytes": im["bytes"], "mask_bytes": gt["bytes"]})
        if (index + 1) % 100 == 0:
            print(f"Fingerprinted {index + 1}/600 train pairs", flush=True)

    duplicates_path = ROOT / "data/duplicates.json"
    duplicates = json.loads(duplicates_path.read_text(encoding="utf-8"))
    observed = {}
    for kind, key in (("image", "identical_images"), ("mask", "identical_masks")):
        observed[kind] = duplicate_groups(records, kind)
        known = []
        for group in duplicates[key]:
            members = sorted(name.split("/", 1)[1] for name in group["files"] if name.startswith("train/"))
            if len(members) > 1:
                known.append(members)
                require(all(next(r for r in records if r["file"] == name)[f"{kind}_md5"] == group["md5"]
                            for name in members), f"Known duplicate content changed: {members}")
        require(observed[kind] == sorted(known), f"Current {kind} duplicate groups differ from recorded audit")
        for members in observed[kind]:
            require(len({name in val_set for name in members}) == 1,
                    f"Duplicate crosses train/validation; no reassignment performed: {members}")
    require(len(observed["image"]) == 5 and len(observed["mask"]) == 1,
            "Unexpected train duplicate group counts")

    quality_path = ROOT / "data/quality.csv"
    with quality_path.open(newline="", encoding="utf-8-sig") as stream:
        quality = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    require(len(quality) == 600 and {r["file"] for r in quality} == set(names), "Train quality rows mismatch")
    selected = [row for row in quality if row["file"] in val_set]
    counts = {"any_bad": sum(r["any_bad"] == "1" for r in selected),
              "LC0": sum(r["LC"] == "0" for r in selected)}
    require(counts == {"any_bad": 28, "LC0": 4}, f"Historical validation quality counts mismatch: {counts}")
    require(sorted(str(p) for p in (DATA / "Original").glob("*.png")) == images and
            sorted(str(p) for p in (DATA / "Ground truth").glob("*.png")) == masks,
            "Dataset filename list changed during reconstruction")

    output = ROOT / "data/splits/A_raw_seed23_split55"
    require(not output.exists(), f"Manifest destination exists; refusing overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".split55_incomplete_{uuid.uuid4().hex}"
    staging.mkdir(exist_ok=False)
    write_csv(staging / "train.csv", [{"file": name} for name in train_names])
    write_csv(staging / "val.csv", [{"file": name} for name in val_names])
    write_csv(staging / "dataset_order.csv", records)
    metadata = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": 55, "model_seed_of_reference": 23,
        "algorithm": "sorted PNG glob; list(range(n)); np.random.seed(55); np.random.shuffle; floor(0.2*n)",
        "manifest_order": "Original shuffled index order, not sampler draw order",
        "counts": {"train": 480, "val": 120, "val_quality": counts},
        "train_duplicate_groups": observed, "crossing_duplicates": [],
        "reference_checkpoint_sha256": EXPECTED,
        "backup_report": str(backup_report), "backup_report_sha256": digest(backup_report)["sha256"],
        "numpy_version": np.__version__,
        "limitations": "The original checkpoint has no filename manifest or dataset hashes. "
                       "This reconstructs the historical algorithm using today's sorted 600 filenames, "
                       "consistent with the recorded counts and duplicate audit. It cannot independently "
                       "prove that filenames or bytes have never changed since training.",
        "policy": "No samples moved, excluded, deduplicated, or reassigned; no training/test evaluation.",
        "files": {name: digest(staging / name) for name in ("train.csv", "val.csv", "dataset_order.csv")},
        "audit_inputs": {str(path.relative_to(ROOT)): digest(path) for path in
                         (duplicates_path, quality_path, ROOT / "benchmark/train_baseline.py",
                          ROOT / "benchmark/datasets/utils.py", Path(__file__).resolve())},
    }
    with (staging / "split.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    # Rename only the newly created staging directory, never any original data.
    require(not output.exists(), "Manifest destination appeared; refusing overwrite")
    staging.rename(output)
    print("SPLIT55 VERIFIED: train=480 val=120; val any_bad=28 LC0=4", flush=True)
    print("DUPLICATES OK: 5 image groups + 1 mask group; none cross the partition", flush=True)
    print("No samples moved, dropped, or reassigned. Existing A records unchanged.", flush=True)
    print("Reconstruction limitation: historical filenames/hashes were not saved in the checkpoint.", flush=True)
    print(f"Manifest directory: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        print("Do not proceed. Share the output; no automatic split repair is performed.",
              file=sys.stderr, flush=True)
        sys.exit(1)

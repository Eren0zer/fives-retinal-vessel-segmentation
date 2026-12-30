"""Read-only preflight checks for the FIVES Windows experiment package."""

import argparse
import csv
import importlib
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "segmentation-models-pytorch": "segmentation_models_pytorch",
    "timm": "timm",
    "OpenCV": "cv2",
    "NumPy": "numpy",
    "SciPy": "scipy",
    "scikit-image": "skimage",
    "openpyxl": "openpyxl",
    "ttach": "ttach",
    "ruamel.yaml": "ruamel.yaml",
    "munch": "munch",
    "loguru": "loguru",
    "matplotlib": "matplotlib",
}


def check_dataset(root):
    failures = []
    quality_path = root / "Quality Assessment.xlsx"
    if not quality_path.is_file():
        failures.append(f"Missing: {quality_path}")
    for split, expected in (("train", 600), ("test", 200)):
        image_dir = root / split / "Original"
        mask_dir = root / split / "Ground truth"
        images = sorted(p.name for p in image_dir.glob("*.png"))
        masks = sorted(p.name for p in mask_dir.glob("*.png"))
        if len(images) != expected or len(masks) != expected:
            failures.append(f"{split}: expected {expected} image/mask pairs, got {len(images)}/{len(masks)}")
        if images != masks:
            failures.append(f"{split}: image/mask filenames do not match")
    return failures


def check_quality_table(path):
    if not path.is_file():
        return ["data/quality.csv missing; run scripts/quality_table.py"]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if (len(train), len(test)) != (600, 200):
        return ["quality.csv must contain 600 train and 200 test rows"]
    bad_train = sum(r["any_bad"] == "1" for r in train)
    bad_test = sum(r["any_bad"] == "1" for r in test)
    if (bad_train, bad_test) != (141, 67):
        return [f"Unexpected low-quality counts: train={bad_train}, test={bad_test}; expected 141/67"]
    return []


def main():
    parser = argparse.ArgumentParser(description="FIVES setup and dataset preflight")
    parser.add_argument("--skip-data", action="store_true", help="Check environment before FIVES is downloaded")
    parser.add_argument("--allow-cpu", action="store_true", help="Only for a non-GPU smoke test")
    args = parser.parse_args()
    failures = []

    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 11):
        failures.append("Use Python 3.11 for the tested dependency set")

    for label, module in REQUIRED_MODULES.items():
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures.append(f"{label}: cannot import ({type(exc).__name__}: {exc})")

    try:
        import torch
        print(f"PyTorch: {torch.__version__}, CUDA build: {torch.version.cuda}")
        if not torch.cuda.is_available():
            if not args.allow_cpu:
                failures.append("CUDA unavailable; check GPU driver and the CUDA PyTorch wheel")
        else:
            props = torch.cuda.get_device_properties(0)
            print(f"GPU: {props.name}, VRAM: {props.total_memory / 2**30:.1f} GiB")
            try:
                x = torch.ones(1, device="cuda")
                print(f"CUDA tensor test: {float((x + 1).item())}")
            except RuntimeError as exc:
                failures.append(f"CUDA computation failed: {exc}")
    except Exception as exc:
        failures.append(f"PyTorch could not be checked: {type(exc).__name__}: {exc}")

    if not args.skip_data:
        failures.extend(check_dataset(ROOT / "data" / "FIVES"))
        failures.extend(check_quality_table(ROOT / "data" / "quality.csv"))

    if failures:
        print("\nPREFLIGHT FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("\nPREFLIGHT PASSED. Environment and requested inputs look ready.")


if __name__ == "__main__":
    main()

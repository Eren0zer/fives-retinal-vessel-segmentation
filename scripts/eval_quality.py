import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage import __version__ as skimage_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from utils.output_provenance import (KNOWN_QUALITY, output_path, begin_output, evaluation_inputs,
                                     verify_bundle, publish)
from utils.split_manifest import file_sha256, require
from utils.data_provenance import json_hash


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(p, g).sum() / s


def cl_dice(p, g):
    sp, sg = skeletonize(p), skeletonize(g)
    if sp.sum() == 0 or sg.sum() == 0:
        return 1.0 if sp.sum() == sg.sum() else 0.0
    tprec = np.logical_and(sp, g).sum() / sp.sum()
    tsens = np.logical_and(sg, p).sum() / sg.sum()
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def boot_mean(vals, rng, n_boot):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(vals), (n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_gap(a, b, rng, n_boot):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    ma = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(axis=1)
    g = ma - mb
    return float(a.mean() - b.mean()), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def fmt(t):
    return f"{t[0]:.4f} ({t[1]:.4f} to {t[2]:.4f})"


def evaluate(pred, out, gt, quality, *, cohort, exclude=None, threshold=None,
             n_boot=2000, seed=0, reuse=False, expected_total=200, expected_quality_sha=KNOWN_QUALITY):
    target = output_path(out)
    require(reuse or not target.exists(), 'Evaluation output exists; use a new directory or explicit --reuse-verified')
    prediction, rows, excluded, sources = evaluation_inputs(pred, quality, gt, cohort, exclude,
                                  expected_total=expected_total, expected_quality_sha=expected_quality_sha)
    saved_threshold = prediction['context']['inference']['threshold']
    threshold = saved_threshold if threshold is None else threshold
    require(threshold == saved_threshold, 'Threshold differs from the recorded model protocol')
    require(type(n_boot) is int and n_boot > 0 and type(seed) is int and seed >= 0,
            'Invalid bootstrap count or seed')
    source_file = Path(__file__).resolve()
    provenance_file = ROOT / 'benchmark/utils/output_provenance.py'
    sources.update({str(source_file): file_sha256(source_file), str(provenance_file): file_sha256(provenance_file)})
    context = {'prediction_context_sha256': prediction['context_sha256'],
               'prediction_manifest_sha256': file_sha256(Path(pred) / 'ARTIFACT.json'),
               'checkpoint_sha256': prediction['context']['checkpoint']['sha256'],
               'config_sha256': prediction['context']['config_sha256'],
               'split_manifest_sha256': prediction['context']['split_manifest_sha256'],
               'model_seed': prediction['context']['effective_config']['seed'],
               'source_arm': Path(prediction['context']['effective_config']['save_dir']).parent.name,
               'tta': prediction['context']['inference']['tta'],
               'cohort': cohort, 'n_total': expected_total, 'n_images': len(rows), 'excluded': excluded,
               'selected_names': [r['file'] for r in rows], 'threshold': threshold,
               'bootstrap': {'n_boot': n_boot, 'seed': seed},
               'metric_versions': {'skimage': skimage_version, 'numpy': np.__version__, 'opencv': cv2.__version__},
               'source_files': sources}
    if target.exists():
        verify_bundle(target, 'evaluation', context)
        print(f'REUSE VERIFIED: {target}', flush=True)
        return target / 'ARTIFACT.json'
    target = begin_output(target)
    args = SimpleNamespace(pred=str(Path(pred).resolve()), out=str(target), gt=str(Path(gt).resolve()),
                           threshold=threshold, n_boot=n_boot, seed=seed)
    exclude = set(excluded)

    per_image = []
    for r in rows:
        pred = cv2.imread(os.path.join(args.pred, r["file"]), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            raise SystemExit(f"missing prediction: {r['file']}")
        gt = cv2.imread(os.path.join(args.gt, r["file"]), cv2.IMREAD_GRAYSCALE)
        require(gt is not None, f"Missing/unreadable ground truth: {r['file']}")
        size = prediction['context']['inference']['size']
        require(pred.shape == (size, size), f"Unexpected prediction resolution: {r['file']}")
        if gt.shape != pred.shape:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
        p = pred.astype(np.float32) / 255.0 >= args.threshold
        g = gt > 127
        per_image.append({**r, "dice": dice(p, g), "cldice": cl_dice(p, g)})

    with open(os.path.join(args.out, "per_image.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)

    rng = np.random.default_rng(args.seed)
    strata = {
        "all": lambda r: True,
        "good": lambda r: r["any_bad"] == "0",
        "bad_any": lambda r: r["any_bad"] == "1",
        "IC_1": lambda r: r["IC"] == "1",
        "IC_0": lambda r: r["IC"] == "0",
        "Blur_1": lambda r: r["Blur"] == "1",
        "Blur_0": lambda r: r["Blur"] == "0",
        "LC_1": lambda r: r["LC"] == "1",
        "LC_0": lambda r: r["LC"] == "0",
        "score_0": lambda r: r["score"] == "0",
    }
    summary = {"n_images": len(per_image), "excluded": sorted(exclude), "strata": {}, "gaps": {},
               "provenance_context_sha256": json_hash(context)}
    lines = ["| stratum | n | Dice (95% CI) | clDice (95% CI) |", "|---|---|---|---|"]
    for name, fn in strata.items():
        sel = [r for r in per_image if fn(r)]
        d = boot_mean([r["dice"] for r in sel], rng, args.n_boot)
        c = boot_mean([r["cldice"] for r in sel], rng, args.n_boot)
        summary["strata"][name] = {"n": len(sel), "dice": d, "cldice": c}
        lines.append(f"| {name} | {len(sel)} | {fmt(d)} | {fmt(c)} |")
    lines += ["", "| gap (good - bad) | n_good / n_bad | Dice gap (95% CI) | clDice gap (95% CI) |", "|---|---|---|---|"]
    for name, hi, lo in (("any", "good", "bad_any"), ("IC", "IC_1", "IC_0"), ("Blur", "Blur_1", "Blur_0"), ("LC", "LC_1", "LC_0")):
        a = [r for r in per_image if strata[hi](r)]
        b = [r for r in per_image if strata[lo](r)]
        d = boot_gap([r["dice"] for r in a], [r["dice"] for r in b], rng, args.n_boot)
        c = boot_gap([r["cldice"] for r in a], [r["cldice"] for r in b], rng, args.n_boot)
        summary["gaps"][name] = {"n_hi": len(a), "n_lo": len(b), "dice": d, "cldice": c}
        lines.append(f"| {name} | {len(a)} / {len(b)} | {fmt(d)} | {fmt(c)} |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "summary.json"), "x") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "summary.md"), "x", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)
    manifest = publish(target, 'evaluation', context, ['per_image.csv', 'summary.json', 'summary.md'])
    print(f'EVALUATION VERIFIED: {manifest}', flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description='Explicit final evaluation of verified prediction artifacts')
    ap.add_argument('--final-evaluate', action='store_true', required=True)
    ap.add_argument('--pred', type=Path, required=True)
    ap.add_argument('--gt', type=Path, default=ROOT / 'data/FIVES/test/Ground truth')
    ap.add_argument('--quality', type=Path, default=ROOT / 'data/quality.csv')
    ap.add_argument('--cohort', choices=['deduplicated', 'full'], required=True)
    ap.add_argument('--exclude', type=Path)
    ap.add_argument('--threshold', type=float, default=None)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reuse-verified', action='store_true')
    args = ap.parse_args()
    exclude = args.exclude
    if args.cohort == 'deduplicated' and exclude is None:
        exclude = ROOT / 'data/test_exclude.txt'
    evaluate(args.pred, args.out, args.gt, args.quality, cohort=args.cohort, exclude=exclude,
             threshold=args.threshold, n_boot=args.n_boot, seed=args.seed, reuse=args.reuse_verified)


if __name__ == "__main__":
    main()

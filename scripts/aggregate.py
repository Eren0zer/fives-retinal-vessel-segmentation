import argparse
import csv
import os
from collections import defaultdict
from glob import glob
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon
from scipy import __version__ as scipy_version

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'benchmark'))
from utils.output_provenance import verify_bundle, output_path, begin_output, publish
from utils.split_manifest import require, file_sha256
STRATA = {
    "all": lambda r: True,
    "good": lambda r: r["any_bad"] == "0",
    "bad_any": lambda r: r["any_bad"] == "1",
    "IC_0": lambda r: r["IC"] == "0",
    "Blur_0": lambda r: r["Blur"] == "0",
    "LC_0": lambda r: r["LC"] == "0",
}
METRICS = ("dice", "cldice")


def load_runs(runs_dir, arms, exclude):
    require(not exclude, 'Select the cohort in eval_quality.py; aggregate cannot drop or restore images')
    data = {}
    reference_context = None
    reference_seeds = None
    for arm in arms:
        seeds = {}
        for path in sorted(glob(os.path.join(runs_dir, arm, "seed*", "eval", "per_image.csv"))):
            seed = os.path.basename(os.path.dirname(os.path.dirname(path)))
            artifact = verify_bundle(Path(path).parent, 'evaluation')
            context = artifact['context']
            require(seed == f"seed{context['model_seed']}", 'Evaluation seed/path mismatch')
            require(arm == ('F_tta' if context['tta'] else context['source_arm']), 'Evaluation arm/path mismatch')
            comparable = {key: context[key] for key in ('cohort', 'threshold', 'split_manifest_sha256', 'selected_names')}
            if reference_context is None:
                reference_context = comparable
            require(comparable == reference_context, 'Evaluation cohort/split/threshold/image set differs between runs')
            with open(path) as f:
                seeds[seed] = {r["file"]: r for r in csv.DictReader(f)}
        require(bool(seeds), f'No verified evaluation found for requested arm: {arm}')
        if reference_seeds is None:
            reference_seeds = set(seeds)
        require(set(seeds) == reference_seeds, 'Seed sets differ between arms; missing runs cannot be averaged silently')
        data[arm] = seeds
    return data


def seed_avg(seeds, files, metric):
    return np.array([np.mean([float(seeds[s][f][metric]) for s in seeds]) for f in files])


def boot_ci(vals, rng, n_boot):
    idx = rng.integers(0, len(vals), (n_boot, len(vals)))
    m = vals[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-evaluate', action='store_true', required=True)
    ap.add_argument("--runs", default=os.path.join(ROOT, "artifacts", "final"))
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--baseline", default="A_raw")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    destination = output_path(args.out)
    require(not destination.exists(), 'Aggregate output already exists; choose a new directory')
    require(args.exclude is None, 'Cohort exclusions belong to eval_quality.py, not aggregate.py')

    exclude = set()
    if args.exclude and os.path.exists(args.exclude):
        with open(args.exclude) as f:
            exclude = {line.strip() for line in f if line.strip()}
    arms = args.arms or sorted(os.path.basename(p) for p in glob(os.path.join(args.runs, "*")) if glob(os.path.join(p, "seed*", "eval", "per_image.csv")))
    data = load_runs(args.runs, arms, exclude)
    if not data:
        raise SystemExit("no runs with eval/per_image.csv found")
    rng = np.random.default_rng(args.seed)
    base = data.get(args.baseline)
    require(base is not None, 'Requested baseline has no verified evaluation')
    source_files = {str(Path(__file__).resolve()): file_sha256(Path(__file__))}
    evaluation_ids = {}
    for arm in data:
        for seed in data[arm]:
            directory = Path(args.runs) / arm / seed / 'eval'
            artifact = verify_bundle(directory, 'evaluation')
            source_files.update(artifact['context']['source_files'])
            for name, record in artifact['files'].items():
                source_files[str((directory / name).resolve())] = record['sha256']
            manifest_path = directory / 'ARTIFACT.json'
            digest = file_sha256(manifest_path)
            source_files[str(manifest_path.resolve())] = digest
            evaluation_ids[f'{arm}/{seed}'] = digest
    aggregate_context = {'evaluations': evaluation_ids, 'baseline': args.baseline,
                         'arms': list(data), 'seed_sets': {arm: sorted(data[arm]) for arm in data},
                         'n_boot': args.n_boot, 'bootstrap_seed': args.seed,
                         'versions': {'numpy': np.__version__, 'scipy': scipy_version, 'matplotlib': None},
                         'statistics': 'Existing image bootstrap, seed mean/std, paired Wilcoxon, Holm; unchanged',
                         'source_files': source_files}

    rows = []
    tests = []
    for arm, seeds in data.items():
        any_seed = next(iter(seeds.values()))
        files = sorted(any_seed)
        meta = any_seed
        for metric in METRICS:
            avg = seed_avg(seeds, files, metric)
            per_seed = {s: np.array([float(seeds[s][f][metric]) for f in files]) for s in seeds}
            stratum_vals = {}
            for name, fn in STRATA.items():
                sel = np.array([fn(meta[f]) for f in files])
                means = [per_seed[s][sel].mean() for s in seeds]
                vals = avg[sel]
                stratum_vals[name] = sel
                row = {"arm": arm, "metric": metric, "stratum": name, "n_images": int(sel.sum()), "n_seeds": len(seeds),
                       "mean": float(np.mean(means)), "std": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0}
                row["ci_lo"], row["ci_hi"] = boot_ci(vals, rng, args.n_boot)
                row["diff_vs_base"] = row["p_raw"] = row["p_holm"] = ""
                if base is not None and arm != args.baseline:
                    bfiles = sorted(set(files) & set(next(iter(base.values()))))
                    bsel = np.array([fn(meta[f]) for f in bfiles])
                    x = seed_avg(seeds, bfiles, metric)[bsel]
                    y = seed_avg(base, bfiles, metric)[bsel]
                    row["diff_vs_base"] = float((x - y).mean())
                    if len(x) > 0 and np.any(x != y):
                        row["p_raw"] = float(wilcoxon(x, y).pvalue)
                        tests.append(row)
                rows.append(row)
            gaps = [per_seed[s][stratum_vals["good"]].mean() - per_seed[s][stratum_vals["bad_any"]].mean() for s in seeds]
            g = avg[stratum_vals["good"]]
            b = avg[stratum_vals["bad_any"]]
            gb = rng.integers(0, len(g), (args.n_boot, len(g)))
            bb = rng.integers(0, len(b), (args.n_boot, len(b)))
            diff = g[gb].mean(axis=1) - b[bb].mean(axis=1)
            rows.append({"arm": arm, "metric": metric, "stratum": "gap_good_minus_bad", "n_images": int(len(g) + len(b)),
                         "n_seeds": len(seeds), "mean": float(np.mean(gaps)),
                         "std": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                         "ci_lo": float(np.percentile(diff, 2.5)), "ci_hi": float(np.percentile(diff, 97.5)),
                         "diff_vs_base": "", "p_raw": "", "p_holm": ""})
    if tests:
        adj = holm(np.array([t["p_raw"] for t in tests]))
        for t, p in zip(tests, adj):
            t["p_holm"] = float(p)

    args.out = str(begin_output(destination))
    fields = ["arm", "metric", "stratum", "n_images", "n_seeds", "mean", "std", "ci_lo", "ci_hi", "diff_vs_base", "p_raw", "p_holm"]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    cols = list(STRATA) + ["gap_good_minus_bad"]
    lines = []
    for metric in METRICS:
        lines.append(f"## {metric} (tohum ort +/- ss; [bootstrap %95 GA]; d vs {args.baseline}, Holm p)")
        lines.append("| arm | " + " | ".join(cols) + " |")
        lines.append("|---|" + "---|" * len(cols))
        for arm in data:
            cells = []
            for c in cols:
                r = next(x for x in rows if x["arm"] == arm and x["metric"] == metric and x["stratum"] == c)
                cell = f"{r['mean']:.4f} +/- {r['std']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]"
                if r["diff_vs_base"] != "":
                    cell += f" d{r['diff_vs_base']:+.4f}"
                    if r["p_holm"] != "":
                        cell += f" p={r['p_holm']:.3g}"
                cells.append(cell)
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        publish(destination, 'aggregate', aggregate_context, ['summary.csv', 'summary.md'])
        return
    for metric in METRICS:
        aggregate_context['versions']['matplotlib'] = matplotlib.__version__
        fig, axes = plt.subplots(1, 2, figsize=(4 + 1.2 * len(data), 4), sharey=True)
        for ax, stratum in zip(axes, ("good", "bad_any")):
            series, labels = [], []
            for arm, seeds in data.items():
                files = sorted(next(iter(seeds.values())))
                meta = next(iter(seeds.values()))
                sel = np.array([STRATA[stratum](meta[f]) for f in files])
                series.append(seed_avg(seeds, files, metric)[sel])
                labels.append(arm)
            ax.boxplot(series, tick_labels=labels, showfliers=False)
            ax.set_title(f"{metric} — {stratum}")
            ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"boxplot_{metric}.png"), dpi=150)
        plt.close(fig)
    publish(destination, 'aggregate', aggregate_context,
            ['summary.csv', 'summary.md', 'boxplot_dice.png', 'boxplot_cldice.png'])


if __name__ == "__main__":
    main()

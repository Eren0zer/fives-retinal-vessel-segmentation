import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict

import openpyxl


def read_quality(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    rows = []
    for sheet, split in (("Train", "train"), ("Test", "test")):
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() for h in next(it)]
        col = {name: header.index(name) for name in ("Disease", "Number", "IC", "Blur", "LC")}
        for r in it:
            if r is None or r[col["Number"]] is None:
                continue
            disease = str(r[col["Disease"]]).strip()
            number = int(r[col["Number"]])
            ic, blur, lc = (int(r[col[k]]) for k in ("IC", "Blur", "LC"))
            rows.append({
                "split": split,
                "file": f"{number}_{disease}.png",
                "disease": disease,
                "number": number,
                "IC": ic,
                "Blur": blur,
                "LC": lc,
                "score": ic + blur + lc,
                "any_bad": int(min(ic, blur, lc) == 0),
            })
    return rows


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_key(name):
    m = re.match(r"(\d+)_([A-Z])\.png$", name)
    return (int(m.group(1)), m.group(2)) if m else (10**9, name)


def duplicate_audit(data_root):
    hashes = {}
    for split in ("train", "test"):
        for kind in ("Original", "Ground truth"):
            d = os.path.join(data_root, split, kind)
            for name in sorted(os.listdir(d)):
                if not name.lower().endswith(".png"):
                    continue
                hashes[(split, kind, name)] = md5_file(os.path.join(d, name))
    groups = defaultdict(list)
    for (split, kind, name), h in hashes.items():
        groups[(kind, h)].append((split, name))
    report = {"identical_images": [], "identical_masks": [], "cross_split_identical_images": []}
    for (kind, h), members in groups.items():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda m: (m[0], file_key(m[1])))
        entry = {"md5": h, "files": [f"{s}/{n}" for s, n in members]}
        key = "identical_images" if kind == "Original" else "identical_masks"
        report[key].append(entry)
        if kind == "Original" and len({s for s, _ in members}) > 1:
            report["cross_split_identical_images"].append(entry)
    for k in report:
        report[k].sort(key=lambda e: e["files"])
    exclude = set()
    for key in ("identical_images", "identical_masks"):
        for e in report[key]:
            test_files = [f.split("/", 1)[1] for f in e["files"] if f.startswith("test/")]
            test_files.sort(key=file_key)
            exclude.update(test_files[1:])
    report["test_exclude"] = sorted(exclude, key=file_key)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/FIVES")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    rows = read_quality(os.path.join(args.data, "Quality Assessment.xlsx"))
    missing = [r for r in rows if not os.path.exists(os.path.join(args.data, r["split"], "Original", r["file"]))]
    if missing:
        raise SystemExit(f"{len(missing)} quality rows without image file, e.g. {missing[:3]}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "quality.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for split in ("train", "test"):
        rs = [r for r in rows if r["split"] == split]
        print(f"{split}: n={len(rs)} IC0={sum(r['IC'] == 0 for r in rs)} Blur0={sum(r['Blur'] == 0 for r in rs)} "
              f"LC0={sum(r['LC'] == 0 for r in rs)} any_bad={sum(r['any_bad'] for r in rs)} "
              f"score0={sum(r['score'] == 0 for r in rs)}")

    report = duplicate_audit(args.data)
    with open(os.path.join(args.out, "duplicates.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "test_exclude.txt"), "w") as f:
        f.write("\n".join(report["test_exclude"]) + ("\n" if report["test_exclude"] else ""))
    print(f"identical images: {len(report['identical_images'])} groups")
    for e in report["identical_images"]:
        print("  " + " == ".join(e["files"]))
    print(f"identical masks: {len(report['identical_masks'])} groups")
    for e in report["identical_masks"]:
        print("  " + " == ".join(e["files"]))
    print(f"cross-split identical images: {len(report['cross_split_identical_images'])}")
    print(f"test exclude (secondary copies): {report['test_exclude']}")


if __name__ == "__main__":
    main()

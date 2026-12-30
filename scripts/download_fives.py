"""Download and verify the official FIVES v1 archive on the user's computer.

No dataset image is redistributed in the project ZIP. The source is Figshare,
article 19688169, file 34969398 (CC BY 4.0).
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
URL = "https://ndownloader.figshare.com/files/34969398"
EXPECTED_BYTES = 1_764_974_308
EXPECTED_MD5 = "789c80dd5376a82063e27fa49192bac9"
ARCHIVE = ROOT / "data" / "downloads" / "FIVES.rar"


def digest(path):
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            md5.update(chunk)
    return md5.hexdigest()


def verified(path):
    return path.is_file() and path.stat().st_size == EXPECTED_BYTES and digest(path) == EXPECTED_MD5


def download():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if verified(ARCHIVE):
        print(f"Verified existing archive: {ARCHIVE}")
        return
    if ARCHIVE.exists():
        raise SystemExit(f"Existing archive is invalid; inspect/rename it manually: {ARCHIVE}")
    partial = ARCHIVE.with_suffix(".rar.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "FIVES-research-setup/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    print(f"Downloading official FIVES v1: {EXPECTED_BYTES / 1e9:.2f} GB")
    with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=90) as response:
        content_range = response.headers.get("Content-Range", "")
        resumed = offset > 0 and response.status == 206 and content_range.startswith(f"bytes {offset}-")
        if offset and not resumed:
            print("Server did not honor HTTP Range; restarting this partial download")
        done = offset if resumed else 0
        with partial.open("ab" if resumed else "wb") as out:
            next_report = done + 64 * 1024 * 1024
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"  {done / 1e9:.2f} / {EXPECTED_BYTES / 1e9:.2f} GB", flush=True)
                    next_report = done + 64 * 1024 * 1024
    if partial.stat().st_size != EXPECTED_BYTES:
        raise SystemExit("Download incomplete; re-run this command to resume")
    print("Checking MD5...")
    if digest(partial) != EXPECTED_MD5:
        raise SystemExit("MD5 mismatch; do not extract. Rename the .part file before retrying")
    partial.replace(ARCHIVE)
    print("FIVES archive verified successfully")


def extract():
    destination = ROOT / "data"
    data_root = destination / "FIVES"
    if (data_root / "Quality Assessment.xlsx").is_file():
        print(f"Dataset folder already exists: {data_root}; skipping extraction")
        return
    if data_root.exists():
        raise SystemExit(f"An incomplete FIVES folder already exists: {data_root}. Inspect it before retrying")
    commands = []
    if shutil.which("tar"):
        commands.append(["tar", "-xf", str(ARCHIVE), "-C", str(destination)])
    sevenzip = shutil.which("7z")
    if not sevenzip and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "7-Zip" / "7z.exe"
        if candidate.is_file():
            sevenzip = str(candidate)
    if sevenzip:
        commands.append([sevenzip, "x", str(ARCHIVE), f"-o{destination}", "-y"])

    for cmd in commands:
        print("Extracting using", Path(cmd[0]).name)
        try:
            subprocess.run(cmd, check=True)
        except (OSError, subprocess.CalledProcessError):
            if data_root.exists():
                raise SystemExit(f"Partial extraction: {data_root}. Inspect before trying another extractor")
            continue
        if (data_root / "Quality Assessment.xlsx").is_file():
            print(f"Extracted: {data_root}")
            return
        raise SystemExit("Extraction finished but data/FIVES/Quality Assessment.xlsx is missing")
    raise SystemExit("Extraction unavailable. Install 7-Zip and extract FIVES.rar into the data folder manually")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="Confirm the 1.76 GB dataset download")
    parser.add_argument("--extract", action="store_true", help="Extract with Windows tar or installed 7-Zip")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("This downloads 1.76 GB from Figshare. Re-run with --yes")
    download()
    if args.extract:
        extract()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Download interrupted; run the command again to resume")

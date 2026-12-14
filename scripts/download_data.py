"""Download the input files from Zenodo, check MD5 sums and unzip them into DATA_ROOT.

Standard library only:  python scripts/download_data.py --data-root PATH

Layout produced:
    DATA_ROOT/zips/<file>.zip
    DATA_ROOT/<file without .zip>/...      (unzipped content)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD = "23261427"  # 10.5281/zenodo.23261427
API = f"https://zenodo.org/api/records/{RECORD}"
FILES = [
    "ReadMe.txt",
    "CTD.zip",
    "Cryo-seep-EK80-cal.zip",
    "Cryo-seep-EK80-02.zip",
    "Cryo-seep-EK80-04.zip",
    "Cryo-seep-EK80-06.zip",
    "Cryo-seep-EK80-07.zip",
]
CHUNK = 1 << 20


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: Path) -> None:
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "gasflux-download"})
    with urllib.request.urlopen(request, timeout=120) as r, part.open("wb") as f:
        shutil.copyfileobj(r, f, CHUNK)
    part.replace(target)


def unzip(archive: Path, dest: Path) -> None:
    done = dest / ".unzipped"
    if done.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not (dest / member).resolve().is_relative_to(root):
                raise RuntimeError(f"unsafe path in {archive.name}: {member}")
        z.extractall(dest)
    done.touch()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--files", nargs="*", default=FILES)
    args = ap.parse_args()

    zips = args.data_root / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(API, headers={"User-Agent": "gasflux-download"})
    with urllib.request.urlopen(request, timeout=120) as r:
        record = {f["key"]: f for f in json.load(r)["files"]}

    failed = []
    for key in args.files:
        info = record[key]
        expected = info["checksum"].removeprefix("md5:")
        target = zips / key
        if not (target.exists() and md5sum(target) == expected):
            print(f"downloading {key} ({info['size'] / 1e6:.1f} MB)", flush=True)
            download(info["links"]["self"], target)
        if md5sum(target) != expected:
            print(f"MD5 MISMATCH {key}", flush=True)
            failed.append(key)
            continue
        print(f"MD5 ok {key}", flush=True)
        if target.suffix == ".zip":
            unzip(target, args.data_root / target.stem)
    print("failed: " + ", ".join(failed) if failed else "all files verified")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

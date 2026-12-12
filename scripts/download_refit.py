"""Download real REFIT Electrical Load Measurements (Cleaned) CSVs from Zenodo (record 5063428).

Downloads only the requested houses (default: Houses 2, 3, 5, 9 — all 4 contain kettle,
microwave, fridge, washing_machine, and dishwasher) into `data/raw/refit/`.

Usage:
    python scripts/download_refit.py --output-dir data/raw/refit --houses 2 3 5 9
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

ZENODO_RECORD_ID = "5063428"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "NILM-REFIT-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out_f:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = 100.0 * downloaded / total
                print(
                    f"\r  Downloading {dest.name}: {downloaded / (1024 * 1024):.1f} / "
                    f"{total / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )
        print()


def download_refit_houses(
    output_dir: str | Path = "data/raw/refit",
    houses: Iterable[int] = (2, 3, 5, 9),
) -> Dict[int, Path]:
    """Download real REFIT CLEAN_House*.csv files from Zenodo record 5063428."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    house_list: List[int] = list(houses)

    # Skip network call if all requested CSVs already exist locally
    existing = {hid: out_dir / f"CLEAN_House{hid}.csv" for hid in house_list}
    if all(p.exists() and p.stat().st_size > 1000 for p in existing.values()):
        print(f"All requested REFIT CSVs already exist in '{out_dir}'.")
        return existing

    print(f"Querying Zenodo API ({ZENODO_API_URL})...")
    req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": "NILM-REFIT-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    files = record.get("files", [])
    files_by_key = {f["key"]: f["links"]["self"] for f in files if "key" in f and "links" in f}

    target_names = {hid: f"CLEAN_House{hid}.csv" for hid in house_list}
    written: Dict[int, Path] = {}

    # Case 1: Individual CLEAN_House*.csv files are hosted directly on Zenodo
    direct_matches = {
        hid: files_by_key[fname]
        for hid, fname in target_names.items()
        if fname in files_by_key
    }
    if direct_matches:
        for hid, url in direct_matches.items():
            dest = out_dir / target_names[hid]
            if dest.exists() and dest.stat().st_size > 1000:
                print(f"  [skip] {dest.name} already exists.")
            else:
                _download_file(url, dest)
            written[hid] = dest
        return written

    # Case 2: Hosted as a .zip archive containing CLEAN_House*.csv
    zip_entries = [(k, url) for k, url in files_by_key.items() if k.lower().endswith(".zip")]
    if not zip_entries:
        raise RuntimeError(
            f"Could not find CLEAN_House*.csv or .zip archive in Zenodo record {ZENODO_RECORD_ID}. "
            f"Available keys: {list(files_by_key.keys())}"
        )

    zip_name, zip_url = zip_entries[0]
    zip_path = out_dir / zip_name
    if not zip_path.exists():
        print(f"Downloading REFIT archive '{zip_name}' from Zenodo...")
        _download_file(zip_url, zip_path)

    wanted_lower = {fname.lower(): hid for hid, fname in target_names.items()}
    print(f"Extracting Houses {house_list} from {zip_name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name.lower()
            if base in wanted_lower:
                hid = wanted_lower[base]
                dest = out_dir / target_names[hid]
                with zf.open(member) as src_f, dest.open("wb") as dst_f:
                    dst_f.write(src_f.read())
                written[hid] = dest
                print(f"  Extracted {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download real REFIT Cleaned CSVs from Zenodo.")
    parser.add_argument("--output-dir", type=str, default="data/raw/refit")
    parser.add_argument("--houses", type=int, nargs="+", default=[2, 3, 5, 9])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = download_refit_houses(output_dir=args.output_dir, houses=args.houses)
    print(f"\nReady! {len(written)} REFIT house CSVs available in '{args.output_dir}'.")


if __name__ == "__main__":
    main()

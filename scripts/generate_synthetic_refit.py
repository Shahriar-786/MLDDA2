"""CLI script to generate realistic synthetic REFIT-format CSVs for instant testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.data.synthetic import generate_synthetic_refit_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate realistic synthetic CLEAN_House*.csv files matching REFIT schema."
    )
    parser.add_argument("--output-dir", type=str, default="data/synthetic")
    parser.add_argument("--houses", type=int, nargs="+", default=[2, 3, 5, 9])
    parser.add_argument("--days", type=int, default=7, help="Number of days per house.")
    parser.add_argument("--sample-period", type=int, default=8, help="Sampling period in seconds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-artifacts", action="store_true", help="Disable injected dropouts/glitches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = generate_synthetic_refit_dataset(
        output_dir=args.output_dir,
        houses=args.houses,
        days=args.days,
        sample_period_sec=args.sample_period,
        seed=args.seed,
        inject_artifacts=not args.no_artifacts,
    )
    print(f"Generated {len(written)} synthetic REFIT house files in '{args.output_dir}':")
    for hid, path in written.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - House {hid}: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

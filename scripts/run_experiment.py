"""Single-command end-to-end NILM benchmark runner.

Runs:
1. Optional synthetic REFIT data generation (if --generate-synthetic is set or data_dir is missing)
2. Step 1-3 training for all 3 architectures (Seq2Point 1D-CNN, CNN-BiGRU, Transformer)
3. Step 4-5 evaluation, metrics export, and publication-ready visualization generation
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full end-to-end NILM benchmark experiment.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/synthetic")
    parser.add_argument("--generate-synthetic", action="store_true")
    parser.add_argument("--synthetic-days", type=int, default=7)
    parser.add_argument("--appliances", type=str, nargs="+", default=None)
    parser.add_argument("--models", type=str, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    py = sys.executable

    data_path = Path(args.data_dir)
    if args.generate_synthetic or not data_path.exists() or not any(data_path.glob("*.csv")):
        _run(
            [
                py,
                str(ROOT / "scripts" / "generate_synthetic_refit.py"),
                "--output-dir",
                args.data_dir,
                "--days",
                str(args.synthetic_days),
            ]
        )

    train_cmd = [
        py,
        str(ROOT / "scripts" / "train.py"),
        "--config",
        args.config,
        "--data-dir",
        args.data_dir,
        "--output-dir",
        args.output_dir,
    ]
    if args.appliances:
        train_cmd.extend(["--appliances", *args.appliances])
    if args.models:
        train_cmd.extend(["--models", *args.models])
    if args.epochs is not None:
        train_cmd.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        train_cmd.extend(["--batch-size", str(args.batch_size)])
    if args.train_stride is not None:
        train_cmd.extend(["--train-stride", str(args.train_stride)])
    _run(train_cmd)

    eval_cmd = [
        py,
        str(ROOT / "scripts" / "evaluate.py"),
        "--config",
        args.config,
        "--data-dir",
        args.data_dir,
        "--artifacts-dir",
        args.output_dir,
    ]
    if args.appliances:
        eval_cmd.extend(["--appliances", *args.appliances])
    if args.models:
        eval_cmd.extend(["--models", *args.models])
    _run(eval_cmd)


if __name__ == "__main__":
    main()

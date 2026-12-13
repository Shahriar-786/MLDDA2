"""Generate a fast-runtime (~3-5 min on Colab T4 GPU) annotated Colab/Kaggle notebook.

Leaves `notebooks/nilm_refit_colab_standalone.ipynb` completely untouched and writes
`notebooks/nilm_refit_colab_fast.ipynb` with:
- All exact same Block-by-Block Teacher Evaluation & Viva notations
- 100% real REFIT data (Houses 2, 5, 3 from Zenodo 5063428)
- Smart runtime optimizations: 14-day Train / 4-day Val / 4-day Test cap, 6 epochs,
  early_stopping_patience=3, train_stride=30, batch_size=256 (~3-5 min total on T4 GPU).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_notebook import build_notebook  # noqa: E402


def build_fast_notebook() -> dict:
    nb = build_notebook()

    for cell in nb["cells"]:
        cid = cell.get("id", "")
        src = "".join(cell["source"])

        if cid == "sec-0-overview":
            src = src.replace(
                "**Teacher Evaluation & Viva-Ready Standalone Colab / Kaggle Notebook**",
                "**Fast-Runtime (~3–5 Min on T4 GPU) Teacher Evaluation & Viva-Ready Colab / Kaggle Notebook**\n\n"
                "> **Runtime Optimization Summary:** Uses **100% real REFIT data** (Houses 2, 5, 3) with a clean **14-day Train / 4-day Val / 4-day Test** slice, `epochs = 6` (`patience = 3`), `train_stride = 30`, and `batch_size = 256`—cutting total 15-model runtime from 45+ minutes down to **~3–5 minutes** on a Colab T4 GPU while keeping all 3 architectures, all 5 appliances, all 4 report plots, and Fault Detection intact.",
            )

        elif cid == "blk-18":
            src = src.replace(
                "Sets `cfg.data.train_stride = 25` so real 2-year REFIT CSVs train quickly on a Colab T4 GPU.",
                "Sets `cfg.training.epochs = 6`, `early_stopping_patience = 3`, `batch_size = 256`, and `train_stride = 30` for fast ~3–5 minute execution on a Colab T4 GPU.",
            )

        elif cid == "cell-run-data":
            src = src.replace(
                "cfg.training.epochs = 15\n    cfg.data.train_stride = 25  # Fast GPU training on real 2-year REFIT files",
                "cfg.training.epochs = 6\n"
                "    cfg.training.early_stopping_patience = 3\n"
                "    cfg.training.batch_size = 256\n"
                "    cfg.training.learning_rate = 1.5e-3\n"
                "    cfg.data.train_stride = 30  # Fast GPU training (~3-5 min total for all 15 models)",
            )
            src = src.replace(
                "ARTIFACTS_DIR = PROJECT_ROOT / 'outputs' / ('synthetic_run' if USE_SYNTHETIC_DEMO else 'refit_run')",
                "ARTIFACTS_DIR = PROJECT_ROOT / 'outputs' / ('synthetic_fast' if USE_SYNTHETIC_DEMO else 'refit_fast')",
            )

        elif cid == "blk-19":
            src = src + (
                "\n- **Fast-Runtime Cap:** Slices **14 real days** for Train (House 2), **4 real days** for Val (House 5), "
                "and **4 real days** for Test (House 3) so all 15 models finish in **~3–5 minutes** instead of 45+ minutes."
            )

        elif cid == "cell-train":
            cap_helper = (
                "TRAIN_DAYS, VAL_DAYS, TEST_DAYS = 14, 4, 4\n\n"
                "def _cap_days(segs, days, dt=8, win=299):\n"
                "    max_steps = days * 86400 // dt\n"
                "    out, total = [], 0\n"
                "    for s in segs:\n"
                "        if total >= max_steps:\n"
                "            break\n"
                "        take = min(len(s.aggregate_watts), max_steps - total)\n"
                "        if take >= win:\n"
                "            s.timestamps = s.timestamps[:take]\n"
                "            s.aggregate_watts = s.aggregate_watts[:take]\n"
                "            s.target_watts = s.target_watts[:take]\n"
                "            s.aggregate_norm = s.aggregate_norm[:take]\n"
                "            s.target_norm = s.target_norm[:take]\n"
                "            s.on_state = s.on_state[:take]\n"
                "            out.append(s)\n"
                "            total += take\n"
                "    return out\n\n"
            )
            src = src.replace("device = torch.device(", cap_helper + "device = torch.device(")
            src = src.replace(
                "    splits = prepare_appliance_splits(app_name, cfg.appliances[app_name], cfg.data)\n",
                "    splits = prepare_appliance_splits(app_name, cfg.appliances[app_name], cfg.data)\n"
                "    splits.train_segments = _cap_days(splits.train_segments, TRAIN_DAYS, cfg.data.sample_period_sec, cfg.data.window_size)\n"
                "    splits.val_segments = _cap_days(splits.val_segments, VAL_DAYS, cfg.data.sample_period_sec, cfg.data.window_size)\n"
                "    splits.test_segments = _cap_days(splits.test_segments, TEST_DAYS, cfg.data.sample_period_sec, cfg.data.window_size)\n",
            )

        lines = src.splitlines()
        cell["source"] = [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)]

    return nb


def main() -> None:
    nb = build_fast_notebook()
    out_path = ROOT / "notebooks" / "nilm_refit_colab_fast.ipynb"
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Verify JSON & embedded file extraction
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for d in [
            "configs",
            "scripts",
            "src/nilm/data",
            "src/nilm/models",
            "src/nilm/training",
            "src/nilm/evaluation",
            "src/nilm/visualization",
        ]:
            (td_path / d).mkdir(parents=True, exist_ok=True)
        written = 0
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                if src.startswith("%%writefile "):
                    first, rest = src.split("\n", 1)
                    rel = first.replace("%%writefile ", "").strip()
                    (td_path / rel).write_text(rest, encoding="utf-8")
                    written += 1

    print(f"Built & verified {out_path} | cells: {len(nb['cells'])} | embedded files: {written}")


if __name__ == "__main__":
    main()

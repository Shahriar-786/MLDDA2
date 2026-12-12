"""Generate the upgraded, richly documented standalone Colab/Kaggle notebook (.ipynb).

Embeds the latest verified source modules from `configs/` and `src/nilm/` (including
fault_detection.py) with detailed academic explanations before every section.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def _md(cell_id: str, text: str) -> Dict[str, Any]:
    lines = text.strip().splitlines()
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def _code(cell_id: str, text: str) -> Dict[str, Any]:
    lines = text.strip().splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def _writefile_cell(cell_id: str, rel_path: str) -> Dict[str, Any]:
    content = (ROOT / rel_path).read_text(encoding="utf-8").rstrip()
    return _code(cell_id, f"%%writefile {rel_path}\n{content}")


def build_notebook() -> Dict[str, Any]:
    cells: List[Dict[str, Any]] = [
        _md(
            "sec-0-overview",
            """# Non-Intrusive Load Monitoring (NILM) & Faulty Appliance Detection on REFIT

**Self-Contained Google Colab / Kaggle GPU Notebook**

### 1. Project Overview & Problem Statement
Non-Intrusive Load Monitoring (NILM)—also called **energy disaggregation**—takes a **single time-series signal** $X(t)$ from a home's main electricity meter and separates it into the individual power consumption $\\hat{y}_k(t)$ of specific household appliances without installing smart plugs on every device.

| Target Appliance | Characteristic Electrical Fingerprint | Max Power | ON Threshold |
| :--- | :--- | :---: | :---: |
| **Kettle** | Sharp, flat rectangular spike lasting 2–4 minutes | 3,100 W | 500 W |
| **Microwave** | Short medium-high pulses (1–5 min), sometimes duty-cycled | 2,000 W | 200 W |
| **Fridge** | Periodic compressor cycles every 30–50 minutes | 400 W | 40 W |
| **Washing Machine** | Long multi-stage cycle: tumbling → water heating → spin spikes | 2,600 W | 20 W |
| **Dishwasher** | Long multi-stage cycle: pump → main heat → rinse → hot dry | 2,600 W | 20 W |

### 2. Why This Notebook Is 100% Self-Contained
Uploading this single `.ipynb` file to Google Colab or Kaggle is enough—**Step 1** automatically creates the modular `configs/` and `src/nilm/` Python package inside your runtime workspace, then executes the complete benchmark:
1. **REFIT 8-Second Data Pipeline** (synthetic REFIT-schema quickstart + 1-line switch to real REFIT CSVs)
2. **Three Deep Learning Architectures** trained on identical preprocessed windows:
   - **Model A:** Seq2Point 1D-CNN (fast midpoint edge baseline)
   - **Model B:** Hybrid 1D-CNN + Bidirectional GRU (recurrent sequence baseline)
   - **Model C:** Transformer Encoder (BERT4NILM-style Self-Attention Seq2Seq)
3. **Dual-Objective Loss (`MSE/L1 + ON/OFF BCE`)**, `AdamW`, Cosine Annealing, CUDA AMP, Early Stopping on Validation MAE (W)
4. **Full Evaluation & Report Visualizations**: MAE, RMSE, SAE (kWh energy error), ON/OFF F1-Score, Train/Val Curves, 24h Disaggregation Overlay, Model Comparison Bars, and Daily Energy Breakdown
5. **Faulty / Abnormal Appliance Detection**: Automated health monitoring flagging excess power draw, stuck-ON cycles, and >30% daily energy spikes.""",
        ),
        _md(
            "sec-1-setup",
            """## Section 1: Environment Check & Package Directory Setup

This cell creates the package folder hierarchy (`configs/` and `src/nilm/...`), puts `src/` onto Python's `sys.path`, and checks GPU availability. On Google Colab, select **Runtime → Change runtime type → T4 GPU** for fast training.""",
        ),
        _code(
            "cell-bootstrap",
            """import os
import sys
from pathlib import Path

for d in [
    'configs',
    'scripts',
    'src/nilm/data',
    'src/nilm/models',
    'src/nilm/training',
    'src/nilm/evaluation',
    'src/nilm/visualization',
]:
    Path(d).mkdir(parents=True, exist_ok=True)

for init_p in [
    'src/nilm/__init__.py',
    'src/nilm/data/__init__.py',
    'src/nilm/training/__init__.py',
    'src/nilm/visualization/__init__.py',
]:
    Path(init_p).touch()

PROJECT_ROOT = Path.cwd()
SRC_PATH = str(PROJECT_ROOT / 'src')
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import torch
print('Working directory:', PROJECT_ROOT)
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))""",
        ),
        _md(
            "sec-2-config",
            """## Section 2: Experiment Configuration & Official REFIT House-Channel Metadata

REFIT records 20 UK homes at **8-second intervals** (`Aggregate` + `Appliance1..Appliance9`). Because each home wires appliances to different sub-meter channels, `REFIT_HOUSE_APPLIANCES` maps exact channel IDs per house.

- **Cross-House Generalization Split (Default):** Train on **House 2** → Validate on **House 5** → Test on completely unseen **House 3**. All three houses exist on Zenodo (`5063428`) and monitor all 5 target appliances.
- **Chronological Split (Optional):** First 70% of days Train, next 15% Validation, final 15% Test (**never randomly shuffled**).""",
        ),
        _writefile_cell("wf-yaml", "configs/default.yaml"),
        _writefile_cell("wf-config", "src/nilm/config.py"),
        _md(
            "sec-3-data",
            """## Section 3: Data Pipeline — Synthetic REFIT Generator, 8s Cleaning & Sliding Windows

### Step 1 & Step 2 Preprocessing Guarantees
1. **Uniform 8s Resampling:** Aligns timestamps onto an exact 8-second grid.
2. **Dropout Handling:** Forward-fills short sensor dropouts (`< 180 seconds`); splits longer outages into separate contiguous `HouseSegment` objects so sliding windows **never** bridge across missing-data gaps.
3. **Glitch Clipping:** Negative readings become `0 W`; extreme spikes are clipped at physical appliance/meter limits.
4. **Leak-Free Normalization:** Aggregate mean $\\mu_{\\text{train}}$ and std $\\sigma_{\\text{train}}$ are computed **strictly on training segments** and saved to `norm_stats.json`.
5. **Shared Windowing (`W = 299` ≈ 40 minutes):** `NILMWindowDataset` yields identical windows (`x`, `y_seq`, `y_mid`, `s_seq`, `s_mid`) to all three architectures.""",
        ),
        _writefile_cell("wf-synth", "src/nilm/data/synthetic.py"),
        _writefile_cell("wf-prep", "src/nilm/data/preprocessing.py"),
        _writefile_cell("wf-ds", "src/nilm/data/dataset.py"),
        _md(
            "sec-4-models",
            """## Section 4: Three Deep Learning Architectures Compared

| Architecture | Output Mode | Parameters | Key Mechanism & Strength |
| :--- | :--- | :---: | :--- |
| **Model A: Seq2Point 1D-CNN** | Midpoint `(B,)` | ~15.3M | 5 Conv1D layers (`10, 8, 6, 5, 5`) → Flatten → Dense(1024). Fast edge detector for Kettle & Microwave. |
| **Model B: Hybrid 1D-CNN + BiGRU** | Full Sequence `(B, W)` | ~490K | 2 denoising Conv1D layers + 2-layer Bidirectional GRU. Tracks periodic & multi-stage cycles. |
| **Model C: Transformer (BERT4NILM)** | Full Sequence `(B, W)` | ~485K | Conv1D stem + sinusoidal positional encoding + 3 Pre-LN Multi-Head Attention blocks + Deconv head. Connects distant cycle phases without recurrent bottlenecks. |""",
        ),
        _writefile_cell("wf-m1", "src/nilm/models/seq2point_cnn.py"),
        _writefile_cell("wf-m2", "src/nilm/models/cnn_bigru.py"),
        _writefile_cell("wf-m3", "src/nilm/models/transformer.py"),
        _writefile_cell("wf-minit", "src/nilm/models/__init__.py"),
        _md(
            "sec-5-train-eval",
            """## Section 5: Dual-Objective Loss, Training Engine, Metrics, Fault Detection & Plots

- **Dual-Objective Loss (`NILMDualLoss`):** Combines continuous power regression (`MSE` or `L1`) with binary ON/OFF `BCEWithLogitsLoss`, using soft gating $\\text{ReLU}(\\hat{y}) \\cdot \\sigma(\\hat{s})$ so appliances stay cleanly near `0 W` when OFF.
- **Evaluation Metrics:** `MAE (W)`, `RMSE (W)`, `SAE = |E_hat - E| / E` (electricity bill accuracy), and `ON/OFF F1-Score`.
- **Faulty Equipment Detection (`fault_detection.py`):** Evaluates disaggregated timelines against healthy baselines to detect high sustained power, stuck-ON compressors/thermostats, and >30% daily kWh spikes.""",
        ),
        _writefile_cell("wf-loss", "src/nilm/training/losses.py"),
        _writefile_cell("wf-trainer", "src/nilm/training/trainer.py"),
        _writefile_cell("wf-metrics", "src/nilm/evaluation/metrics.py"),
        _writefile_cell("wf-infer", "src/nilm/evaluation/inference.py"),
        _writefile_cell("wf-fault", "src/nilm/evaluation/fault_detection.py"),
        _writefile_cell("wf-eval-init", "src/nilm/evaluation/__init__.py"),
        _writefile_cell("wf-plots", "src/nilm/visualization/plots.py"),
        _writefile_cell("wf-download", "scripts/download_refit.py"),
        _md(
            "sec-6-datasource",
            """## Section 6: Real REFIT Dataset (Default) vs. Synthetic Quickstart

- **Real REFIT (`USE_SYNTHETIC_DEMO = False`, Default):** Automatically uses Kaggle/Google Drive REFIT CSVs if present, or downloads `CLEAN_House2.csv`, `CLEAN_House3.csv`, and `CLEAN_House5.csv` directly from **Zenodo (`https://zenodo.org/records/5063428`)** into `data/raw/refit/`. Uses `train_stride = 25` so real 2-year CSVs train fast on Colab/Kaggle T4 GPUs.
- **Synthetic Quickstart (`USE_SYNTHETIC_DEMO = True`):** Generates synthetic REFIT-schema CSVs offline in ~5 seconds for rapid testing.""",
        ),
        _code(
            "cell-run-data",
            """import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from nilm.config import load_config
from nilm.data.synthetic import generate_synthetic_refit_dataset

USE_SYNTHETIC_DEMO = False  # Set True for instant offline synthetic test
SYNTHETIC_DAYS = 10

cfg = load_config(PROJECT_ROOT / 'configs' / 'default.yaml')
cfg.training.num_workers = 2 if os.name != 'nt' else 0

if USE_SYNTHETIC_DEMO:
    DATA_DIR = PROJECT_ROOT / 'data' / 'synthetic'
    generate_synthetic_refit_dataset(
        output_dir=DATA_DIR,
        houses=[2, 3, 5],
        days=SYNTHETIC_DAYS,
        sample_period_sec=cfg.data.sample_period_sec,
        seed=cfg.seed,
    )
    cfg.training.epochs = 12
    cfg.data.train_stride = 5
else:
    # Auto-detect existing Kaggle or Google Drive REFIT folder, else download from Zenodo 5063428
    candidate_dirs = [
        Path('/content/drive/MyDrive/REFIT'),
        Path('/kaggle/input/uk-refit-smart-meter-electrical-load'),
        Path('/kaggle/input/refit-electrical-load-measurements'),
        PROJECT_ROOT / 'data' / 'raw' / 'refit',
    ]
    found_dir = next((d for d in candidate_dirs if (d / 'CLEAN_House2.csv').exists()), None)
    if found_dir is not None:
        DATA_DIR = found_dir
        print('Found existing real REFIT CSVs in:', DATA_DIR)
    else:
        DATA_DIR = PROJECT_ROOT / 'data' / 'raw' / 'refit'
        sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
        from download_refit import download_refit_houses
        download_refit_houses(output_dir=DATA_DIR, houses=[2, 3, 5])

    cfg.training.epochs = 15
    cfg.data.train_stride = 25  # Fast GPU training on real 2-year REFIT files

cfg.data.data_dir = str(DATA_DIR)
ARTIFACTS_DIR = PROJECT_ROOT / 'outputs' / ('synthetic_run' if USE_SYNTHETIC_DEMO else 'refit_run')
cfg.artifacts_dir = str(ARTIFACTS_DIR)

APPLIANCES = ['kettle', 'microwave', 'fridge', 'washing_machine', 'dishwasher']
MODELS = ['seq2point_cnn', 'cnn_bigru', 'transformer']

print('Package loaded successfully! | Data directory:', DATA_DIR)
print('Artifacts will be saved to:', ARTIFACTS_DIR)""",
        ),
        _md(
            "sec-7-train",
            """## Section 7: Train All Three Models Across All Five Appliances

Trains **5 appliances × 3 architectures = 15 models** using `AdamW`, Cosine Annealing, CUDA AMP, and Early Stopping on Validation MAE (Watts). Every model trains on the exact same preprocessed windows.""",
        ),
        _code(
            "cell-train",
            """from nilm.data.dataset import NILMWindowDataset
from nilm.data.preprocessing import prepare_appliance_splits
from nilm.models import build_model, count_parameters
from nilm.training.trainer import seed_everything, train_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
splits_cache = {}
histories = {}

for app_name in APPLIANCES:
    print(f'\\n================ {app_name.upper()} ================')
    splits = prepare_appliance_splits(app_name, cfg.appliances[app_name], cfg.data)
    splits_cache[app_name] = splits
    histories[app_name] = {}

    train_ds = NILMWindowDataset(splits.train_segments, window_size=cfg.data.window_size, stride=cfg.data.train_stride)
    val_ds = NILMWindowDataset(splits.val_segments, window_size=cfg.data.window_size, stride=max(cfg.data.train_stride, 5))

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.training.num_workers, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size * 2, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=(device.type == 'cuda'))

    for model_name in MODELS:
        seed_everything(cfg.seed)
        model = build_model(model_name, window_size=cfg.data.window_size, model_kwargs=cfg.models.get(model_name, {}))
        print(f'Training {model_name} ({count_parameters(model):,} params)...')
        res = train_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            stats=splits.stats,
            train_cfg=cfg.training,
            output_dir=ARTIFACTS_DIR,
            device=device,
        )
        histories[app_name][model_name] = res.history""",
        ),
        _md(
            "sec-8-eval",
            """## Section 8: Unseen Test House Evaluation (House 3)

Reconstructs full continuous timelines on completely unseen **House 3** and computes **MAE (W), RMSE (W), SAE, ON/OFF F1-Score, and kWh totals**, exporting `metrics_summary.csv`.""",
        ),
        _code(
            "cell-eval",
            """from nilm.evaluation.inference import predict_segments
from nilm.evaluation.metrics import compute_nilm_metrics
from nilm.models import MODEL_DISPLAY_NAMES

all_metrics = []
timelines_by_model = {m: {} for m in MODELS}
shared_ts, shared_agg = None, None

for app_name in APPLIANCES:
    splits = splits_cache[app_name]
    for model_name in MODELS:
        ckpt_path = ARTIFACTS_DIR / app_name / model_name / 'best.pt'
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(model_name, window_size=cfg.data.window_size, model_kwargs=cfg.models.get(model_name, {}))
        model.load_state_dict(ckpt['model_state_dict'])

        timeline = predict_segments(
            model=model,
            segments=splits.test_segments,
            stats=splits.stats,
            window_size=cfg.data.window_size,
            seq2seq_stride=cfg.data.seq2seq_eval_stride,
            batch_size=max(64, cfg.training.batch_size),
            loss_type=cfg.training.loss_type,
            use_gate=cfg.training.use_gate,
            device=device,
        )
        m = compute_nilm_metrics(
            y_true_watts=timeline.actual_watts,
            y_pred_watts=timeline.predicted_watts,
            on_threshold=cfg.appliances[app_name].on_threshold,
            sample_period_sec=cfg.data.sample_period_sec,
            appliance=app_name,
            model_name=model_name,
        )
        all_metrics.append(m)
        timelines_by_model[model_name][app_name] = {
            'actual': timeline.actual_watts,
            'predicted': timeline.predicted_watts,
        }
        if shared_ts is None or len(timeline.timestamps) < len(shared_ts):
            shared_ts = timeline.timestamps
            shared_agg = timeline.aggregate_watts

metrics_df = pd.DataFrame([m.to_dict() for m in all_metrics])
metrics_df.to_csv(ARTIFACTS_DIR / 'metrics_summary.csv', index=False)
display(metrics_df[['appliance', 'model_name', 'mae_watts', 'rmse_watts', 'sae', 'f1_score', 'actual_kwh', 'predicted_kwh']].round(3))""",
        ),
        _md(
            "sec-9-plots",
            """## Section 9: Report Visualizations (Loss Curves, Model Comparison, 24h Overlay & Energy Share)

Generates and saves all four publication-grade figures into `outputs/.../figures/`.""",
        ),
        _code(
            "cell-plots",
            """from nilm.visualization.plots import (
    plot_daily_energy_breakdown,
    plot_disaggregation_overlay,
    plot_model_comparison_bars,
    plot_training_curves,
)

figures_dir = ARTIFACTS_DIR / 'figures'

# 1. Training & Validation Loss Curves per appliance
for app_name in APPLIANCES:
    fig = plot_training_curves(histories[app_name], appliance=app_name, save_path=figures_dir / f'loss_curves_{app_name}.png')
    plt.show()

# 2. Model Comparison Bar Chart (MAE & ON/OFF F1)
fig = plot_model_comparison_bars(all_metrics, save_path=figures_dir / 'model_comparison_mae_f1.png')
plt.show()

# Identify best overall model by lowest mean MAE
best_model = str(metrics_df.groupby('model_name')['mae_watts'].mean().idxmin())
best_label = MODEL_DISPLAY_NAMES[best_model]
print(f'Best overall model by mean MAE: {best_label}')

# 3. 24-Hour Disaggregation Overlay Plot
aligned_apps = {
    app: {
        'actual': data['actual'][:len(shared_ts)],
        'predicted': data['predicted'][:len(shared_ts)],
    }
    for app, data in timelines_by_model[best_model].items()
}
fig = plot_disaggregation_overlay(
    timestamps=shared_ts,
    aggregate_watts=shared_agg,
    appliance_timelines=aligned_apps,
    model_label=best_label,
    hours=24.0,
    sample_period_sec=cfg.data.sample_period_sec,
    save_path=figures_dir / f'disaggregation_overlay_{best_model}.png',
)
plt.show()

# 4. Daily Energy Breakdown Chart
best_metrics = [m for m in all_metrics if m.model_name == best_model]
fig = plot_daily_energy_breakdown(
    metrics_for_model=best_metrics,
    model_label=best_label,
    save_path=figures_dir / f'energy_breakdown_{best_model}.png',
)
plt.show()""",
        ),
        _md(
            "sec-10-faults",
            """## Section 10: Faulty / Abnormal Appliance Detection Demo

Demonstrates how NILM's isolated appliance predictions enable **automated predictive maintenance** by flagging abnormal sustained power draw, stuck-ON compressor/thermostat cycles, and >30% daily kWh spikes.""",
        ),
        _code(
            "cell-faults",
            """from nilm.evaluation.fault_detection import analyze_appliance_health, inject_demo_fault

steps_day = 86400 // cfg.data.sample_period_sec
one_day_preds = {
    app: timelines_by_model[best_model][app]['predicted'][:steps_day]
    for app in APPLIANCES
}

print('--- 1) Healthy Unseen House 3 Day ---')
healthy_df = pd.DataFrame([a.to_dict() for a in analyze_appliance_health(one_day_preds, cfg.data.sample_period_sec)])
display(healthy_df[['appliance', 'status', 'issue', 'observed_value', 'extra_daily_kwh']])

print('\\n--- 2) Simulated Faulty Fridge (Broken Door Seal) ---')
faulty_preds = inject_demo_fault(one_day_preds, 'Faulty Fridge (Broken Door Seal — 95 min Continuous + 255W)', cfg.data.sample_period_sec)
fault_df = pd.DataFrame([a.to_dict() for a in analyze_appliance_health(faulty_preds, cfg.data.sample_period_sec)])
display(fault_df[['appliance', 'status', 'issue', 'possible_cause', 'extra_daily_kwh']])""",
        ),
        _md(
            "sec-11-limitations",
            """## Section 11: Real-World Limitations & Conclusion

- **Signature Overlap:** Appliances with similar power levels and durations (e.g., 2,000 W kettle vs. toaster or hair dryer) can cause confusion without additional features.
- **Cross-House Domain Shift:** Unseen homes have different appliance brands, compressor duty cycles, and wash programs.
- **Unknown Background Loads:** Lights, laptops, TVs, and chargers appear in the main meter as non-stationary noise.
- **Live Web App:** Deploy `app.py` on Streamlit Community Cloud (`https://loadmonitor.streamlit.app/`) to present live disaggregation, activity logs, bill breakdown, and fault alerts.""",
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    out_path = ROOT / "notebooks" / "nilm_refit_colab_standalone.ipynb"
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Verify extraction & imports in a clean temporary directory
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
        for init_p in [
            "src/nilm/__init__.py",
            "src/nilm/data/__init__.py",
            "src/nilm/training/__init__.py",
            "src/nilm/visualization/__init__.py",
        ]:
            (td_path / init_p).touch()

        written = 0
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                if src.startswith("%%writefile "):
                    first, rest = src.split("\n", 1)
                    rel = first.replace("%%writefile ", "").strip()
                    (td_path / rel).write_text(rest, encoding="utf-8")
                    written += 1

        sys.path.insert(0, str(td_path / "src"))
        from nilm.config import load_config
        from nilm.evaluation.fault_detection import analyze_appliance_health

        cfg = load_config(td_path / "configs" / "default.yaml")
        assert cfg.data.window_size == 299
        assert callable(analyze_appliance_health)

    print(f"Built & verified {out_path} | cells: {len(nb['cells'])} | embedded files: {written}")


if __name__ == "__main__":
    main()

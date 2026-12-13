"""Generate the fully annotated, teacher-evaluation-ready standalone Colab/Kaggle notebook (.ipynb).

Every code block is preceded by a concise, structured explanation card covering:
- What happens in this exact block
- Key classes, functions, and PyTorch/Pandas syntax used
- A 1-sentence Teacher Viva / Defense Tip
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

**Teacher Evaluation & Viva-Ready Standalone Colab / Kaggle Notebook**

### Project Goal (In One Sentence)
Given **one single main electricity meter signal** $X(t)$ from a house, our deep learning models separate it into the individual power consumption $\\hat{y}_k(t)$ of **5 appliances** (**Kettle, Microwave, Fridge, Washing Machine, Dishwasher**) without installing smart plugs—and then flag **faulty / abnormal appliances** consuming excess electricity.

### Quick Map of Every Block in This Notebook
- **Block 1:** Create project folders & check GPU (`torch.cuda.is_available()`)
- **Blocks 2–3:** Experiment settings (`default.yaml`) & official REFIT house-channel metadata (`config.py`)
- **Blocks 4–6:** Data Pipeline — Synthetic generator (`synthetic.py`), 8s cleaning/resampling/splitting/normalization (`preprocessing.py`), and PyTorch sliding-window dataset (`dataset.py`)
- **Blocks 7–10:** Three Deep Learning Models — **Model A** (`Seq2PointCNN`), **Model B** (`CNNBiGRU`), **Model C** (`NILMTransformer`), and Model Factory (`models/__init__.py`)
- **Blocks 11–12:** Dual-Objective Loss (`losses.py`) & Training Engine (`trainer.py`)
- **Blocks 13–17:** Metrics (`metrics.py`), Full-Timeline Inference (`inference.py`), Fault Detection (`fault_detection.py`), Report Plots (`plots.py`), and Zenodo Real REFIT Downloader (`download_refit.py`)
- **Blocks 18–22:** **Execution** — Load/Download Real REFIT (Houses 2, 5, 3) → Train 3 Models × 5 Appliances → Evaluate on Unseen House 3 → Generate 4 Report Plots → Run Faulty Appliance Detection Demo.""",
        ),
        # --- BLOCK 1 ---
        _md(
            "blk-1",
            """## Block 1: Environment Setup & GPU Check
- **What happens:** Creates the `configs/`, `scripts/`, and `src/nilm/` folders inside Colab's `/content` workspace, adds `src/` to `sys.path` so `import nilm` works, and verifies that the NVIDIA T4 GPU is active.
- **Key syntax:**
  - `Path(d).mkdir(parents=True, exist_ok=True)` — safely creates nested folders without error if they already exist.
  - `sys.path.insert(0, SRC_PATH)` — tells Python where to find our custom `nilm` package.
  - `torch.cuda.is_available()` — checks if GPU acceleration is enabled.
- **Teacher Viva Tip:** *"This notebook is 100% self-contained: `%%writefile` writes our modular Python package into Colab automatically so anyone can reproduce our results with one click."*""",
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
        # --- BLOCK 2 ---
        _md(
            "blk-2",
            """## Block 2: Hyperparameters & Split Configuration (`configs/default.yaml`)
- **What happens:** Writes all experiment settings into one clean YAML file instead of hardcoding magic numbers.
- **Key settings to know for Viva:**
  - `sample_period_sec: 8` — REFIT's native 8-second smart-meter sampling rate.
  - `max_ffill_gap_sec: 180` — forward-fill short dropouts (< 3 minutes); split longer outages.
  - `window_size: 299` — `299 × 8s ≈ 40 minutes` of aggregate power per input window.
  - `train_houses: [2]`, `val_houses: [5]`, `test_houses: [3]` — strict **Cross-House Generalization Split** (all 3 houses exist on Zenodo `5063428` and monitor all 5 appliances).
  - `loss_type: "dual"`, `bce_weight: 0.3` — Dual-Objective Loss (Power Regression + ON/OFF BCE).
- **Teacher Viva Tip:** *"Centralizing hyperparameters in YAML ensures all three architectures are compared fairly under identical preprocessing, window size, and training rules."*""",
        ),
        _writefile_cell("wf-yaml", "configs/default.yaml"),
        # --- BLOCK 3 ---
        _md(
            "blk-3",
            """## Block 3: Config Loader & Official REFIT Channel Mapping (`src/nilm/config.py`)
- **What happens:** Defines strongly typed Python `@dataclass` objects (`DataConfig`, `TrainingConfig`, `ApplianceSpec`, `ExperimentConfig`) and the official `REFIT_HOUSE_APPLIANCES` dictionary.
- **Why `REFIT_HOUSE_APPLIANCES` matters:** In REFIT, `Appliance8` is the **Kettle** in House 2, but `Appliance9` is the **Kettle** in House 3! This dictionary maps each house's exact channel column automatically.
- **Key function:** `load_config("configs/default.yaml")` parses YAML into typed config objects.
- **Teacher Viva Tip:** *"Because each UK home wired appliances to different sub-meter channels, we use the official REFIT metadata mapping (Murray et al., 2017) to align every appliance accurately."*""",
        ),
        _writefile_cell("wf-config", "src/nilm/config.py"),
        # --- BLOCK 4 ---
        _md(
            "blk-4",
            """## Block 4: Realistic Synthetic REFIT Generator (`src/nilm/data/synthetic.py`)
- **What happens:** Optional offline generator (`generate_synthetic_refit_dataset`) that creates REFIT-format `CLEAN_House*.csv` files with realistic appliance fingerprints, background noise, dropouts, and sensor glitches for fast offline testing.
- **Note:** When `USE_SYNTHETIC_DEMO = False` (our default in Block 18), this generator is skipped and **real REFIT CSVs from Zenodo** are used instead.
- **Teacher Viva Tip:** *"We built a schema-matched synthetic generator only for unit testing and offline prototyping; our main evaluation runs on real REFIT smart-meter data."*""",
        ),
        _writefile_cell("wf-synth", "src/nilm/data/synthetic.py"),
        # --- BLOCK 5 ---
        _md(
            "blk-5",
            """## Block 5: Step 1 & Step 2 Data Preprocessing (`src/nilm/data/preprocessing.py`)
- **What happens:** Implements the complete **leakage-free** time-series preprocessing pipeline:
  1. `load_refit_house(...)` — reads only `Unix/Time`, `Aggregate`, target `ApplianceX`, and `Issues` (fast & memory-safe on multi-GB CSVs), removes duplicate timestamps, and marks `Issues == 1` rows as `NaN`.
  2. `clean_and_resample_house(...)` — resamples to a uniform **8-second grid** (`resample('8s').mean()`), forward-fills short dropouts up to 180s (`ffill(limit=22)`), clips negatives to `0 W` and glitches to `max_watts`, and splits across long outages into contiguous `HouseSegment` blocks so **no sliding window ever crosses a missing-data gap**.
  3. `prepare_appliance_splits(...)` — performs **Cross-House** or **Chronological (70/15/15)** splitting (NEVER random row shuffling!), computes aggregate `mean` & `std` **strictly on training data**, saves them in `NormalizationStats` (`norm_stats.json`), scales target power to `[0, 1]`, and creates binary `on_state = (watts >= on_threshold)`.
- **Teacher Viva Tip:** *"We never shuffle time-series rows and we compute Z-score mean/std strictly on the training house so there is zero data leakage into validation or test House 3."*""",
        ),
        _writefile_cell("wf-prep", "src/nilm/data/preprocessing.py"),
        # --- BLOCK 6 ---
        _md(
            "blk-6",
            """## Block 6: Shared PyTorch Sliding-Window Dataset (`src/nilm/data/dataset.py`)
- **What happens:** Wraps contiguous `HouseSegment` objects into a memory-efficient PyTorch `Dataset` (`NILMWindowDataset`) that slices overlapping windows of length `W = 299` (~40 minutes) without duplicating arrays in RAM.
- **What `__getitem__` returns for every window:**
  - `x`: shape `(1, 299)` — normalized aggregate main-meter window (input to all 3 models).
  - `y_seq`, `s_seq`: shape `(299,)` — full-window target wattage & binary ON/OFF labels (for **Seq2Seq** Models B & C).
  - `y_mid`, `s_mid`: scalar — midpoint target wattage & ON/OFF label at index `149` (for **Seq2Point** Model A).
- **Teacher Viva Tip:** *"Returning both midpoint and full-sequence labels from the exact same `NILMWindowDataset` guarantees a 100% fair comparison across all three architectures."*""",
        ),
        _writefile_cell("wf-ds", "src/nilm/data/dataset.py"),
        # --- BLOCK 7 ---
        _md(
            "blk-7",
            """## Block 7: Model A — Seq2Point 1D-CNN (`src/nilm/models/seq2point_cnn.py`)
- **What happens:** Implements the classic **Seq2Point 1D-CNN** baseline (Zhang et al., AAAI 2018) upgraded with a dual output head.
- **Layer-by-layer flow:**
  - Input `(B, 1, 299)` → 5 `nn.Conv1d` layers (channels `30, 30, 40, 50, 50`; kernels `10, 8, 6, 5, 5`; `padding="same"`) + `ReLU`
  - `nn.Flatten()` → `nn.Linear(50 * 299, 1024)` + `ReLU` + `Dropout(0.1)`
  - Dual midpoint heads: `power_head` → `(B,)` and `on_head` → `(B,)`
- **Parameters:** ~15.3M (mostly in the large `Flatten → Dense(1024)` layer).
- **Teacher Viva Tip:** *"Seq2Point 1D-CNN is our fast edge-detection baseline—very strong on short sharp spikes like Kettle and Microwave, but predicts only one midpoint per window."*""",
        ),
        _writefile_cell("wf-m1", "src/nilm/models/seq2point_cnn.py"),
        # --- BLOCK 8 ---
        _md(
            "blk-8",
            """## Block 8: Model B — Hybrid 1D-CNN + BiGRU (`src/nilm/models/cnn_bigru.py`)
- **What happens:** Combines local convolutional edge extraction with recurrent sequence memory (**Seq2Seq**).
- **Layer-by-layer flow:**
  - Input `(B, 1, 299)` → 2 lightweight `nn.Conv1d` layers (kernels `7, 5`, channels `32 → 64`) to denoise the raw signal and extract power jumps.
  - `transpose(1, 2)` → `(B, 299, 64)` → 2-layer **Bidirectional GRU** (`nn.GRU(..., bidirectional=True)`), outputting `(B, 299, 256)` capturing both past and future context.
  - `nn.LayerNorm` → linear projection → dual Seq2Seq heads outputting `power_pred (B, 299)` and `on_logits (B, 299)`.
- **Parameters:** ~490K (~30× smaller than Seq2Point CNN!).
- **Teacher Viva Tip:** *"Adding a Bidirectional GRU lets the model remember earlier stages of a cycle—crucial for periodic fridges and multi-stage washing machines."*""",
        ),
        _writefile_cell("wf-m2", "src/nilm/models/cnn_bigru.py"),
        # --- BLOCK 9 ---
        _md(
            "blk-9",
            """## Block 9: Model C — Transformer Encoder / BERT4NILM-Style (`src/nilm/models/transformer.py`)
- **What happens:** Implements a modern **BERT4NILM-style Transformer Encoder** (**Seq2Seq**) using Multi-Head Self-Attention.
- **Layer-by-layer flow:**
  - **Conv1D Embedding Stem:** 2 `Conv1d` layers (second with `stride=2`) compress 299 raw samples into `150` temporal tokens of dimension `d_model = 128` (4× faster self-attention!).
  - **Sinusoidal Positional Encoding:** Adds time-position information (`SinusoidalPositionalEncoding`) so attention knows temporal order.
  - **3 Pre-LN Transformer Encoder Blocks:** `nn.TransformerEncoderLayer(d_model=128, nhead=4, norm_first=True, activation="gelu")` directly connects distant timesteps (e.g., linking water heating to spin spikes 20 minutes later).
  - **Deconvolution Head:** `nn.ConvTranspose1d(stride=2)` upsamples back to exact length `299`, followed by `1×1 Conv1d` dual heads for `power_pred (B, 299)` and `on_logits (B, 299)`.
- **Parameters:** ~485K (most compact and strongest overall!).
- **Teacher Viva Tip:** *"Self-attention links distant phases of a 40-minute appliance cycle in parallel without recurrent bottlenecks, achieving our lowest validation MAE with 30× fewer parameters than Seq2Point."*""",
        ),
        _writefile_cell("wf-m3", "src/nilm/models/transformer.py"),
        # --- BLOCK 10 ---
        _md(
            "blk-10",
            """## Block 10: Model Factory (`src/nilm/models/__init__.py`)
- **What happens:** Provides `build_model(model_name, window_size, model_kwargs)` and `count_parameters(model)` so our training and evaluation loops can swap between `seq2point_cnn`, `cnn_bigru`, and `transformer` cleanly with one string.
- **Teacher Viva Tip:** *"Using a model factory guarantees identical training, checkpointing, and evaluation code across all three architectures."*""",
        ),
        _writefile_cell("wf-minit", "src/nilm/models/__init__.py"),
        # --- BLOCK 11 ---
        _md(
            "blk-11",
            """## Block 11: Dual-Objective Loss Function (`src/nilm/training/losses.py`)
- **What happens:** Defines `NILMDualLoss`, solving the #1 problem in NILM: appliances are OFF 85–97% of the day, so standard MSE pushes predictions toward `0 W`.
- **Formula:**
  $$\\mathcal{L} = \\mathcal{L}_{\\text{reg}}(\\text{ReLU}(\\hat{y}) \\cdot \\sigma(\\hat{s}),\\ y) + 0.3 \\cdot \\text{BCEWithLogitsLoss}(\\hat{s},\\ s)$$
- **Key syntax:** `apply_output_head()` multiplies predicted power by the ON probability `torch.sigmoid(on_logits)` (soft gating), forcing standby noise cleanly to `0 W`.
- **Teacher Viva Tip:** *"Dual-Objective Loss jointly teaches the network both WHEN an appliance is ON (via BCE) and HOW MANY WATTS it draws (via MSE/L1)."*""",
        ),
        _writefile_cell("wf-loss", "src/nilm/training/losses.py"),
        # --- BLOCK 12 ---
        _md(
            "blk-12",
            """## Block 12: PyTorch Training Engine (`src/nilm/training/trainer.py`)
- **What happens:** Runs the full epoch-by-epoch training & validation loop (`train_model`) with best-practice deep learning engineering:
  - `seed_everything(42)` — reproducible results.
  - `torch.optim.AdamW` + `CosineAnnealingLR` — smooth weight decay and learning-rate decay.
  - `torch.amp.autocast` + `GradScaler` — Automatic Mixed Precision (FP16) for ~2× faster GPU training on Colab T4.
  - `clip_grad_norm_(..., 1.0)` — prevents exploding gradients in BiGRU/Transformer.
  - **Early Stopping on Validation MAE (in denormalized Watts):** saves the best weights to `best.pt`, `norm_stats.json`, and `history.json`.
- **Teacher Viva Tip:** *"We monitor Early Stopping on real-world Validation MAE in Watts (not normalized loss) so the saved checkpoint is directly optimal for power accuracy."*""",
        ),
        _writefile_cell("wf-trainer", "src/nilm/training/trainer.py"),
        # --- BLOCK 13 ---
        _md(
            "blk-13",
            """## Block 13: Evaluation Metrics (`src/nilm/evaluation/metrics.py`)
- **What happens:** Computes all four standard NILM metrics in `compute_nilm_metrics`:
  1. **MAE (Watts):** $\\frac{1}{N}\\sum |\\hat{y}_t - y_t|$ (primary instantaneous accuracy metric).
  2. **RMSE (Watts):** $\\sqrt{\\frac{1}{N}\\sum (\\hat{y}_t - y_t)^2}$ (penalizes missed high-wattage spikes).
  3. **SAE (Signal Aggregate Error):** $\\frac{|\\hat{E} - E|}{E}$ where $E$ is total kWh (measures electricity bill accuracy).
  4. **ON/OFF F1-Score (+ Precision & Recall):** converts continuous Watts to binary ON/OFF using `on_threshold`.
- **Teacher Viva Tip:** *"We report all four complementary metrics because low MAE alone can hide missed ON events, while SAE proves whether the total kWh electricity bill is accurate."*""",
        ),
        _writefile_cell("wf-metrics", "src/nilm/evaluation/metrics.py"),
        # --- BLOCK 14 ---
        _md(
            "blk-14",
            """## Block 14: Full-Timeline Inference & Event Log (`src/nilm/evaluation/inference.py`)
- **What happens:** Reconstructs a full continuous 24-hour+ power timeline from sliding windows:
  - For **Seq2Point**, pads both ends by `W // 2` and stitches midpoint predictions.
  - For **Seq2Seq** (CNN-BiGRU, Transformer), slides overlapping windows (`stride = 32`) and **averages overlapping predictions** for smooth, artifact-free timelines.
  - `extract_on_off_events(...)` converts the predicted wattage curve into a human-readable activity log (start time, end time, duration, peak W, Wh).
- **Teacher Viva Tip:** *"Overlap-averaging across Seq2Seq windows eliminates boundary artifacts and produces clean appliance timelines."*""",
        ),
        _writefile_cell("wf-infer", "src/nilm/evaluation/inference.py"),
        # --- BLOCK 15 ---
        _md(
            "blk-15",
            """## Block 15: Faulty / Abnormal Appliance Detection (`src/nilm/evaluation/fault_detection.py`)
- **What happens:** Uses NILM's disaggregated appliance curves to automatically detect **faulty equipment consuming more electricity than normal** via 3 physical rules:
  1. **High Sustained Power:** 95th-percentile ON wattage > healthy max (e.g., Fridge > 210 W).
  2. **Stuck-ON / Continuous Run:** continuous ON duration > healthy limit (e.g., Fridge > 55 min → broken door seal / failing compressor).
  3. **Excessive Daily kWh:** daily energy > 30% above healthy baseline.
- **Teacher Viva Tip:** *"This extends NILM from passive monitoring into predictive maintenance—flagging faulty appliances and estimating wasted monthly cost without extra sensors."*""",
        ),
        _writefile_cell("wf-fault", "src/nilm/evaluation/fault_detection.py"),
        _writefile_cell("wf-eval-init", "src/nilm/evaluation/__init__.py"),
        # --- BLOCK 16 ---
        _md(
            "blk-16",
            """## Block 16: Publication-Quality Report Plots (`src/nilm/visualization/plots.py`)
- **What happens:** Defines all 4 required Step 5 visualizations:
  1. `plot_training_curves` — Train/Val Loss & Val MAE curves comparing all 3 models.
  2. `plot_disaggregation_overlay` — 24h gray Aggregate top panel + Actual (solid) vs. Predicted (dashed) appliance panels.
  3. `plot_model_comparison_bars` — Grouped bar charts of MAE and ON/OFF F1 across all 3 models & 5 appliances.
  4. `plot_daily_energy_breakdown` — 100% stacked Actual vs. Predicted kWh share + kWh bar chart.""",
        ),
        _writefile_cell("wf-plots", "src/nilm/visualization/plots.py"),
        # --- BLOCK 17 ---
        _md(
            "blk-17",
            """## Block 17: Automatic Real REFIT Downloader (`scripts/download_refit.py`)
- **What happens:** Queries the **Zenodo REST API** (`https://zenodo.org/api/records/5063428`) and downloads only the 3 real UK house CSVs needed (`CLEAN_House2.csv`, `CLEAN_House3.csv`, `CLEAN_House5.csv`) directly into `data/raw/refit/` (skipping any file already downloaded).
- **Teacher Viva Tip:** *"Our pipeline downloads real open-source REFIT data directly from Zenodo (DOI 10.5281/zenodo.5063428) so the entire experiment is 100% reproducible."*""",
        ),
        _writefile_cell("wf-download", "scripts/download_refit.py"),
        # --- BLOCK 18 ---
        _md(
            "blk-18",
            """## Block 18 (RUN): Load Real REFIT Dataset (Houses 2, 5, 3)
- **What happens:** Executes data acquisition.
  - With `USE_SYNTHETIC_DEMO = False` (default): checks Google Drive / Kaggle first, otherwise downloads `CLEAN_House2.csv`, `CLEAN_House3.csv`, and `CLEAN_House5.csv` from Zenodo into `data/raw/refit/`.
  - Sets `cfg.data.train_stride = 25` so real 2-year REFIT CSVs train quickly on a Colab T4 GPU.
  - Flip `USE_SYNTHETIC_DEMO = True` anytime if you want a 5-second offline synthetic test.""",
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
        # --- BLOCK 19 ---
        _md(
            "blk-19",
            """## Block 19 (RUN): Train All 3 Deep Learning Models Across All 5 Appliances
- **What happens:** Loops over all 5 appliances (`kettle`, `microwave`, `fridge`, `washing_machine`, `dishwasher`):
  1. Calls `prepare_appliance_splits(...)` to clean, resample, split (**Train H2 / Val H5 / Test H3**), and normalize.
  2. Builds `NILMWindowDataset` and PyTorch `DataLoader`s (`batch_size=128`, `pin_memory=True` on CUDA).
  3. Trains `seq2point_cnn`, `cnn_bigru`, and `transformer` with `train_model(...)`, printing epoch loss & validation MAE (W) and saving the best checkpoint `best.pt` for each run.""",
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
        # --- BLOCK 20 ---
        _md(
            "blk-20",
            """## Block 20 (RUN): Evaluate All 15 Checkpoints on Unseen House 3
- **What happens:** Loads each saved `best.pt`, runs `predict_segments(...)` on completely unseen **House 3**, computes **MAE, RMSE, SAE, ON/OFF F1, Actual kWh, Predicted kWh**, saves `metrics_summary.csv`, and displays the full comparison table.""",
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
        # --- BLOCK 21 ---
        _md(
            "blk-21",
            """## Block 21 (RUN): Display & Save All 4 Report Figures
- **What happens:** Automatically selects the winning model (lowest average MAE across all 5 appliances) and renders + saves all four figures into `outputs/.../figures/`:
  1. Training & Validation Loss / MAE Curves
  2. Model Comparison Bar Chart (MAE & ON/OFF F1)
  3. 24-Hour Disaggregation Overlay (Aggregate + Actual vs. Predicted)
  4. Daily Energy Breakdown (Actual vs. Predicted kWh & % Share)""",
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
        # --- BLOCK 22 ---
        _md(
            "blk-22",
            """## Block 22 (RUN): Faulty / Abnormal Appliance Detection Demo
- **What happens:** Runs `analyze_appliance_health(...)` on a 24-hour slice of the winning model's predictions, then injects a realistic **Faulty Fridge (Broken Door Seal — 95 min continuous run + 255 W)** to demonstrate real-time fault alerting and wasted energy calculation.""",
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
            """## Key Limitations & Bonus Live Web App (For Your Final Viva)
- **Signature Overlap:** Appliances with similar wattage & duration (e.g., 2,000 W kettle vs. toaster/hair dryer) can confuse the model.
- **Cross-House Domain Shift:** Unseen homes have different appliance brands, compressor cycles, and wash programs.
- **Unknown Background Loads:** Lights, laptops, TVs, and chargers appear as non-stationary noise layered on top of target signals.
- **Live Public Web App:** Deployed free on Streamlit Community Cloud at **https://loadmonitor.streamlit.app/**.""",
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

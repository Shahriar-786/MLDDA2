# Non-Intrusive Load Monitoring (NILM) — Deep Learning Energy Disaggregation on REFIT

A complete, modular **PyTorch** project for Non-Intrusive Load Monitoring (NILM) on the **REFIT Electrical Load Measurements** dataset (8-second smart-meter sampling across 20 UK homes), comparing three core deep learning architectures on identical preprocessed sliding windows:

1. **Model A — Seq2Point 1D-CNN (`seq2point_cnn`)**: 5-layer Conv1D (`kernels 10, 8, 6, 5, 5`) + Dense(1024) predicting midpoint wattage and ON/OFF logit. Fast baseline strong on sharp edges (kettle, microwave).
2. **Model B — Hybrid 1D-CNN + BiGRU (`cnn_bigru`)**: 2 denoising/edge-extracting Conv1D layers feeding a 2-layer Bidirectional GRU for Seq2Seq disaggregation of long multi-stage appliances (fridge, washing machine, dishwasher).
3. **Model C — Transformer Encoder (`transformer`, BERT4NILM-style)**: Conv1D embedding stem + sinusoidal positional encoding + Pre-LN Multi-Head Self-Attention encoder blocks + deconvolutional Seq2Seq head linking distant cycle phases without recurrent bottlenecks.

Includes a **realistic synthetic REFIT CSV generator** (matching official `CLEAN_House*.csv` channel layouts, appliance signatures, cross-house domain shift, dropouts, and sensor glitches) so you can run, test, and visualize the entire pipeline immediately before downloading multi-GB REFIT files.

---

## Project Structure

```text
MLDDA2/
├── configs/
│   └── default.yaml                     # Hyperparameters, REFIT split config, appliance thresholds
├── notebooks/
│   └── nilm_refit_colab_kaggle.ipynb    # Ready-to-run Google Colab / Kaggle GPU notebook
├── scripts/
│   ├── generate_synthetic_refit.py      # Generate synthetic REFIT CSVs for instant testing
│   ├── train.py                         # Train one or all 3 models on one or all 5 appliances
│   ├── evaluate.py                      # Evaluate checkpoints, export CSV metrics & all 4 report plots
│   └── run_experiment.py                # One-command end-to-end benchmark runner
├── src/nilm/
│   ├── config.py                        # YAML config loader + official REFIT house-channel mapping
│   ├── data/
│   │   ├── synthetic.py                 # Realistic synthetic REFIT generator
│   │   ├── preprocessing.py             # Resampling (8s), <3 min ffill, gap splitting, glitch clipping, train-only normalization
│   │   └── dataset.py                   # Memory-efficient sliding-window PyTorch Dataset (Seq2Point + Seq2Seq)
│   ├── models/
│   │   ├── seq2point_cnn.py             # Model A: Seq2Point 1D-CNN
│   │   ├── cnn_bigru.py                 # Model B: Hybrid 1D-CNN + BiGRU
│   │   └── transformer.py               # Model C: BERT4NILM-style Transformer Encoder
│   ├── training/
│   │   ├── losses.py                    # Standard L1/MSE + Dual-Objective Loss (Regression + ON/OFF BCE + soft gating)
│   │   └── trainer.py                   # AdamW, Cosine/Plateau LR, AMP, Early Stopping on Val MAE (W)
│   ├── evaluation/
│   │   ├── metrics.py                   # MAE (W), RMSE (W), SAE, ON/OFF F1/Precision/Recall, kWh
│   │   └── inference.py                 # Full-timeline reconstruction (midpoint stitching & overlap-averaging) + event log
│   └── visualization/
│       └── plots.py                     # All 4 Step 5 report plots
└── tests/
    ├── test_data_pipeline.py
    ├── test_metrics_and_plots.py
    └── test_models_and_training.py
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> On Google Colab or Kaggle GPU runtimes, PyTorch + CUDA are preinstalled; only `PyYAML` (already present in most runtimes) is needed.

### 2. Run Instantly with Synthetic REFIT Data

Generate synthetic `CLEAN_House2.csv`, `CLEAN_House3.csv`, `CLEAN_House5.csv`, and `CLEAN_House9.csv` and execute the full train + evaluate + plotting pipeline:

```bash
python scripts/run_experiment.py \
  --generate-synthetic \
  --synthetic-days 7 \
  --epochs 10 \
  --output-dir outputs/synthetic_demo
```

Or run each step individually:

```bash
# Step A: Generate synthetic REFIT CSVs
python scripts/generate_synthetic_refit.py --output-dir data/synthetic --days 7

# Step B: Train all 3 models on specific or all appliances
python scripts/train.py --data-dir data/synthetic --appliances kettle fridge washing_machine --epochs 15

# Step C: Evaluate on unseen House 3 and generate all 4 Step 5 report figures
python scripts/evaluate.py --data-dir data/synthetic --appliances kettle fridge washing_machine
```

### 3. Switch to the Real REFIT Dataset

1. Download the free **REFIT Electrical Load Measurements (Cleaned)** CSVs (`CLEAN_House2.csv`, `CLEAN_House3.csv`, `CLEAN_House5.csv`, `CLEAN_House9.csv`) automatically from Zenodo (`https://zenodo.org/records/5063428`) using:
   ```bash
   python scripts/download_refit.py --output-dir data/raw/refit --houses 2 3 5 9
   ```
   *(Or download manually from [Zenodo Record 5063428](https://zenodo.org/records/5063428), [University of Strathclyde PurePortal](https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements-cleaned), or Kaggle `"UK REFIT Smart Meter Electrical Load"`.)*
2. Run training and evaluation using `--data-dir data/raw/refit` (recommended `--train-stride 25` for fast GPU training on 2-year CSVs):

```bash
python scripts/train.py --data-dir data/raw/refit --train-stride 25 --output-dir outputs/refit_real
python scripts/evaluate.py --data-dir data/raw/refit --artifacts-dir outputs/refit_real
```

> **Cross-House vs. Chronological Splits**: By default (`configs/default.yaml`), `split_mode: "cross_house"` trains on **Houses 2 & 5**, validates on **House 9**, and tests on completely unseen **House 3** (all four houses monitor Kettle, Microwave, Fridge, Washing Machine, and Dishwasher). Pass `--split-mode chronological` to train on the first 70% of days, validate on the next 15%, and test on the final 15% of a single house without random shuffling.

### 4. Google Colab / Kaggle GPU Workflow

Upload this repository (or clone it from GitHub) into Colab/Kaggle and open [`notebooks/nilm_refit_colab_kaggle.ipynb`](notebooks/nilm_refit_colab_kaggle.ipynb). Toggle `USE_SYNTHETIC_DEMO = False` and set `DATA_DIR` to your Kaggle input or Google Drive REFIT directory.

---

## Core Design Highlights

- **Leakage-Free Preprocessing**: Aggregate mean/std and target scaling parameters are computed *strictly* on training segments and saved to `norm_stats.json` alongside every checkpoint.
- **Gap-Safe Contiguous Windowing**: Short sensor dropouts (`< 180s`) are forward-filled; longer outages split the timeline into separate contiguous `HouseSegment`s so sliding windows never bridge across multi-hour gaps.
- **Dual-Objective Loss (`NILMDualLoss`)**: Combines continuous wattage regression (MSE or L1) with Binary Cross-Entropy (`BCEWithLogitsLoss`) on binary ON/OFF state (`y >= on_threshold`), with soft gating `ReLU(y_hat) * sigmoid(s_hat)` to eliminate standby drift.
- **Metrics & Visualizations**: Exports `metrics_summary.csv` (MAE, RMSE, SAE, ON/OFF F1, Precision, Recall, Actual vs. Predicted kWh) and generates all 4 report figures in `outputs/figures/`:
  1. `loss_curves_<appliance>.png` — Train/Val Loss & Val MAE curves across all 3 models.
  2. `disaggregation_overlay_<model>.png` — 24-hour gray Aggregate + Actual (solid) vs. Predicted (dashed) appliance timelines.
  3. `model_comparison_mae_f1.png` — Grouped bar chart of MAE (W) and ON/OFF F1 per appliance across all 3 architectures.
  4. `energy_breakdown_<model>.png` — Actual vs. Predicted kWh percentage share and energy totals.

---

## Real-World NILM Limitations (For Your Technical Report)

1. **Signature Overlap**: Appliances with similar wattage plateaus and durations (e.g., a 2,000W kettle vs. a 2,000W toaster or hair dryer) can cause false positives when only one is in the labeled target set.
2. **Cross-House Domain Shift**: Different appliance brands and models in unseen homes exhibit distinct compressor duty cycles, heating wattages, and wash programs, causing MAE/F1 drops compared to same-house chronological splits.
3. **Unmetered Background Noise ("Unknown" Loads)**: Main electricity meters capture lights, chargers, TVs, laptops, and HVAC systems that act as non-stationary background noise layered on top of target appliances.

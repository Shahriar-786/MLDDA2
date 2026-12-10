# NILM Deep Learning Project — Visual Workflow & Architecture Guide

This guide illustrates **how the project runs end-to-end**, **which deep learning architectures it compares**, and **how to execute it rigorously** without common time-series pitfalls.

---

## 1. End-to-End Project Execution Workflow

```mermaid
flowchart TD
    A["1. Raw Smart-Meter Data (REFIT 8s CSVs)\nCLEAN_House2, House3, House5, House9\nColumns: Time, Unix, Aggregate, Appliance1..9, Issues"] --> B

    B["2. Data Cleaning & Resampling\n- Uniform 8-second grid\n- Forward-fill short dropouts (< 3 min)\n- Split long outages (> 3 min) into contiguous segments\n- Clip negatives (< 0W) & sensor glitches"] --> C

    C["3. Strict Time-Series Split (NO Random Shuffling)\nCross-House: Train [H2, H5] | Val [H9] | Test [H3]\n(or Chronological: 70% Train | 15% Val | 15% Test)"] --> D

    D["4. Leak-Free Normalization & Windowing\n- Compute Aggregate mean & std on TRAIN ONLY\n- Scale target power to [0, 1] & create binary ON/OFF labels\n- Slice into overlapping windows W = 299 (~40 min)"] --> E

    E{"5. Train 3 Deep Learning Models\non Identical Windows"}
    E --> M1["Model A: Seq2Point 1D-CNN\nPredicts midpoint wattage + ON/OFF"]
    E --> M2["Model B: Hybrid 1D-CNN + BiGRU\nPredicts full sequence + ON/OFF"]
    E --> M3["Model C: Transformer (BERT4NILM)\nSelf-Attention Seq2Seq + ON/OFF"]

    M1 --> L
    M2 --> L
    M3 --> L

    L["6. Dual-Objective Training Engine\n- Loss: MSE/L1 (Watts) + BCEWithLogitsLoss (ON/OFF)\n- Optimizer: AdamW + Cosine LR + CUDA AMP\n- Early Stopping on Validation MAE (Watts)\n- Save best.pt + norm_stats.json + history.json"] --> V

    V["7. Unseen Test House Evaluation\n- Reconstruct full 24h+ timeline\n- Metrics: MAE (W), RMSE (W), SAE (kWh), ON/OFF F1\n- Extract ON/OFF Activity Events"] --> OUT

    OUT["8. Outputs & Live Presentation\n- 4 Report Figures (Loss, 24h Overlay, MAE/F1 Bars, Energy Share)\n- Interactive Streamlit Dashboard (app.py): Bill & Activity Log"]
```

---

## 2. Deep Learning Methods Compared

All three models receive the **exact same normalized input tensor** `X` of shape `(Batch, 1, 299)` and output both **continuous power** and **ON/OFF logits** for dual-objective learning:

```mermaid
flowchart LR
    IN["Input Window X\nShape: (B, 1, 299)\n~40 min of Aggregate Power"] --> A1
    IN --> B1
    IN --> C1

    subgraph ModelA ["Model A: Seq2Point 1D-CNN (Fast Edge Baseline)"]
        A1["5x Conv1D + ReLU\nKernels: 10, 8, 6, 5, 5"] --> A2["Flatten -> Dense (1024)\n+ Dropout"]
        A2 --> A3["Dual Midpoint Head\nPower(t_mid) & ON_logit(t_mid)\nBest for: Kettle, Microwave"]
    end

    subgraph ModelB ["Model B: Hybrid 1D-CNN + BiGRU (Recurrent Sequence)"]
        B1["2x Conv1D Denoising Stem\nKernels: 7, 5"] --> B2["2-Layer Bidirectional GRU\nCaptures Past + Future Context"]
        B2 --> B3["LayerNorm -> Dual Seq2Seq Head\nPower(1..299) & ON_logits(1..299)\nBest for: Fridge, Multi-Stage Cycles"]
    end

    subgraph ModelC ["Model C: Transformer Encoder (BERT4NILM-Style)"]
        C1["Conv1D Embedding Stem\n2x Downsample -> 150 Tokens"] --> C2["Sinusoidal Positional Encoding\n+ 3x Pre-LN Multi-Head Attention"]
        C2 --> C3["ConvTranspose1D Deconv Head\nPower(1..299) & ON_logits(1..299)\nBest for: Long 40+ min Cycles"]
    end
```

| Architecture | Output Mode | Parameters | Key Strength | Trade-Off |
| :--- | :--- | :---: | :--- | :--- |
| **Seq2Point 1D-CNN** | Midpoint `(B,)` | ~15.3M | Sharp turn-on/turn-off edges (Kettle, Microwave) | Large dense layer; misses long multi-stage context |
| **Hybrid CNN + BiGRU** | Full Sequence `(B, W)` | ~490K | Lightweight; tracks periodic & multi-stage cycles | Sequential recurrence can saturate on very long gaps |
| **Transformer (BERT4NILM)** | Full Sequence `(B, W)` | ~485K | Direct long-range self-attention across 40+ min cycles | Needs warmup/cosine LR & AMP for best stability |

---

## 3. How to Execute It More Correctly (Engineering Best Practices)

> [!IMPORTANT]
> Following these 6 rules separates a scientifically rigorous NILM study from a flawed one:

1. **Never Shuffle Time-Series Rows Before Splitting**
   - Randomly shuffling rows leaks nearly identical adjacent timesteps into both train and test sets, artificially inflating F1 and MAE.
   - Always use **Cross-House Split** (`Train: H2, H5 → Val: H9 → Unseen Test: H3`) to prove real-world generalization, or a strict **Chronological Split** (`70% / 15% / 15%`).
2. **Compute Normalization Statistics Strictly on Training Data**
   - Compute `agg_mean` and `agg_std` **only** on training segments, save them in `norm_stats.json`, and apply those exact numbers to validation, test, and live dashboard inference.
3. **Never Slide Windows Across Missing-Data Outages**
   - Forward-fill only short dropouts (`< 3 min`). For longer sensor outages, split the timeline into separate contiguous `HouseSegment` blocks so no sliding window stitches two different days together.
4. **Prevent Sparse-Appliance Zero Collapse (Washing Machine / Dishwasher)**
   - Appliances like dishwashers are OFF >95% of the day, so pure MSE or hard `ReLU` gating can collapse to predicting `0W` everywhere.
   - Use **Dual-Objective Loss** (Regression + ON/OFF `BCEWithLogitsLoss`), and for very sparse appliances, use `Softplus` instead of `ReLU` plus class-balanced `pos_weight` so ON events receive strong gradients.
5. **Evaluate on All Four Complementary Metrics**
   - **MAE (W)**: Overall average wattage accuracy.
   - **RMSE (W)**: Penalizes missed high-power spikes (kettle/heating phases).
   - **SAE**: Total daily/weekly energy accuracy (`|E_hat - E| / E`) — directly tied to electricity bill estimation.
   - **ON/OFF F1-Score**: Proves the model actually detects *when* the appliance ran, not just low average error.
6. **Run Fast Iterations First, Then Full REFIT Training**
   - Verify the pipeline end-to-end on synthetic REFIT data (`--days 7 --train-stride 15`) in ~6–8 minutes on Colab T4 GPU before launching a full multi-month real REFIT run (`--train-stride 5`, 25 epochs).

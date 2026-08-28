# Healthcare ECG — Complete Project Document
> Compiled reference for presentation, viva, and interviews. All information is drawn from the actual project files.

---

## 1. What This Project Is

An end-to-end machine learning pipeline that reads a raw 12-lead ECG recording and automatically classifies it as **Normal**, **Arrhythmia**, or **Other cardiac condition**. It also produces a confidence score, a risk level, and explainable clinical metrics — and exposes a Next.js dashboard for interactive review.

**One-liner for interviews:**
> *"I built an ECG classification system using a hybrid approach: I convert 12-lead ECG signals into Continuous Wavelet Transform scalogram images — 2D time-frequency representations — and feed them through a frozen EfficientNet-B4 model to extract 1,792-dimensional feature embeddings. A LightGBM classifier trained on those embeddings classifies each recording as Normal, Arrhythmia, or Other. On a 200-record test set from the PhysioNet/CinC 2020 challenge, it achieved 92% accuracy, 97.1% weighted AUC, and most importantly, 95.6% arrhythmia recall — the key clinical safety metric."*

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | PhysioNet / Computing in Cardiology (CinC) Challenge 2020 |
| Records used | 1,000 ECG recordings |
| Format | `.mat` (signal array) + `.hea` (metadata header) |
| Sampling rate | 500 Hz |
| Leads | 12 (standard clinical ECG) |
| Typical duration | ~10 seconds, 5,000 samples per lead |
| Matrix shape | 12 leads x 5,000 samples = 60,000 values per recording |
| Training set | 800 records |
| Test set | 200 records |

### Class Mapping (SNOMED-CT Codes)

| Class | Label | SNOMED-CT Code | Clinical Description |
|---|---|---|---|
| Normal | 0 | 426783006 | Normal Sinus Rhythm — regular rhythm, normal rate 60–100 bpm |
| Arrhythmia | 1 | 164889003, 164890007, 426177001 | Atrial Fibrillation / Tachycardias — irregular atrial activity, absent P-waves |
| Other | 2 | All other codes | Bradycardias, Bundle Branch Blocks, incomplete diagnoses |

---

## 3. Pipeline Architecture

```
[ Raw ECG Records ] (.mat signal + .hea metadata)
        |
        |---> src/ecg_io.py         : Parse demographics, annotations, map labels
        |
        |---> src/preprocessing.py : Bandpass filter (0.5–40 Hz), z-score normalize
        |
        |---> TWO PARALLEL FEATURE PATHS:
        |
        |    TABULAR BRANCH (interpretability)
        |    src/handcrafted_features_v2.py
        |    - Extracts 17 temporal, amplitude, HRV parameters
        |
        |    DEEP BRANCH (waveform morphology)
        |    src/scalogram.py
        |    - CWT on leads I, II, V5 → 3-channel 224x224 image
        |    notebooks/04_efficientnet_embeddings.ipynb
        |    - Frozen EfficientNet-B4 → 1,792-dim embedding vector
        |
        v
[ Hybrid Feature Fusion ]
  Concatenate handcrafted features + deep embeddings
        |
        |---> Stratified 80/20 Train/Test Split
        |---> StandardScaler (fit on train only)
        |---> PCA Reduction (30 components on deep feature block)
        |
        v
[ LightGBM Classifier ]
        |
        |---> Accuracy, Macro-F1, Per-class F1, Confusion Matrix
        └---> Versioned artifacts saved to outputs/deep_features/models/
```

---

## 4. Feature Engineering

### A — Handcrafted Features (17 dimensions)

**Time-Domain Statistical Features:**

| Feature | What It Captures |
|---|---|
| Mean | Baseline electrical offset |
| Std Dev | Overall amplitude variability |
| Max / Min | Peak voltage extremes |
| Signal Energy | Total electrical power of recording |
| Zero Crossing Rate | Frequency characteristics and noise density |
| Skewness | Asymmetry — flags tall T-waves |
| Kurtosis | Peakedness — flags sharp R-wave spikes |

**Heart Rate Variability (HRV) Features:**

| Feature | Description |
|---|---|
| Heart Rate (HR) | Beats per minute from RR intervals |
| Mean RR | Average time between consecutive heartbeats |
| SDNN | Total HRV — std dev of all RR intervals |
| RMSSD | Short-term HRV — key AFib indicator |
| pNN50 | % of consecutive RR differences exceeding 50 ms |
| RR Range | Max RR - Min RR |
| RR CV | SDNN / RR_mean (normalized HRV dispersion) |
| QRS Width Proxy Mean/Std | Estimated from +/- 30ms window around each R-peak |

### B — Deep Features (1,792 dimensions via EfficientNet-B4)

1. **CWT Scalogram**: Continuous Wavelet Transform using complex Morlet wavelet across 0.5–40 Hz frequency range
2. **3-Channel Stacking**: Lead I → Red, Lead II → Green, Lead V5 → Blue (orthogonal clinical axes)
3. **Log Power Scaling**: P = log(1 + |C|^2), then min-max normalization to [0, 255]
4. **EfficientNet-B4**: Pretrained on ImageNet (19M parameters). Classification head removed. Activations from global average pooling layer = 1,792-dim embedding vector

---

## 5. Why These Choices

**Why CWT Scalograms instead of raw 1D signal?**
> Raw 12-lead signal is 60,000 values. CWT converts it to a 2D time-frequency image where the QRS complex appears as a burst of high-frequency energy, and AF looks like chaotic irregular bursts. Image form lets us use powerful pretrained vision models.

**Why EfficientNet-B4?**
> One of the strongest image encoders for its size. B4 gives 1,792-dimensional embeddings — rich enough to capture subtle patterns. Larger variants would be slower; B4 is the right prototype-to-production balance.

**Why NOT fine-tune EfficientNet on ECG data?**
> 800 training records is extremely small for a 19M-parameter network. Fine-tuning would overfit severely. Using it as a frozen feature extractor and training only LightGBM avoids this.

**Why LightGBM on top of EfficientNet?**
> Trains in seconds, handles class imbalance with `is_unbalance=True`, does not overfit on 800 records, easy to tune, interpretable via SHAP.

**Why is Arrhythmia Recall the most important metric?**
> Missing an arrhythmia (false negative) is far more dangerous than flagging a normal ECG (false positive). A missed arrhythmia could mean stroke or cardiac arrest. An extra review is just one more cardiologist check.

---

## 6. Experiments Run

| Strategy | Description | Outcome |
|---|---|---|
| Handcrafted only | 17 HRV/waveform features → LightGBM | Lower performance; fails on noisy signals |
| Hybrid (full) | 17 handcrafted + 1,792 EfficientNet concat → LightGBM | Did not consistently beat B4-only on 800 records |
| **EfficientNet-B4 only** | 1,792-dim embeddings → LightGBM | **Best — final model** |

---

## 7. Results

### Prototype (EfficientNet-B0, 300 records)

| Metric | Target | Observed |
|---|---|---|
| Test Accuracy | >= 80% | **88.33%** |
| Test Macro-F1 | >= 80% | **80.00%** |
| Arrhythmia Recall | — | 91.3% |
| Normal Recall | — | 62.5% |
| Other Recall | — | 100.0% |

### Production (EfficientNet-B4, 1,000 records) — FINAL MODEL

| Metric | Target | Observed |
|---|---|---|
| Test Accuracy | >= 80% | **92.00%** |
| Test Macro-F1 | >= 80% | **89.52%** |
| Weighted-F1 | — | **91.8%** |
| Weighted AUC | — | **97.1%** |
| Arrhythmia Recall | — | **95.6%** |
| Normal Recall | — | 74.3% |
| Other Recall | — | 96.6% |

---

## 8. Project File Structure

```
healthcare project/
├── config.py                           # All paths, seeds, model configs
├── train_model.py                      # Central training entry point
├── ecgtrain.py                         # ECG-specific training logic
├── splitfed_train.py                   # SplitFed federated training loop
├── splitfed_config.py                  # SplitFed configuration
├── predict.py                          # Inference on new ECG records
├── extract.py                          # Feature extraction utilities
├── explain.py                          # SHAP explanations
├── dashboard.py                        # Plotly/Dash visualization dashboard
├── ecg_dataset.csv                     # Raw dataset index
├── model.pkl                           # Saved LightGBM model (1.7 MB)
├── model.pth                           # Saved PyTorch model weights
├── scaler.pkl                          # Fitted StandardScaler
├── label_mapping.csv                   # SNOMED-CT code → label mapping
├── predictions.csv                     # Inference outputs
├── src/
│   ├── ecg_io.py                       # Data loading, label mapping, SNOMED parsing
│   ├── preprocessing.py                # Bandpass filter, z-score normalization
│   ├── scalogram.py                    # CWT scalogram generation
│   ├── handcrafted_features_v2.py      # 17-dim clinical feature extraction
│   └── hybrid_predictor.py            # Production inference with artifact hash check
├── notebooks/
│   └── 04_efficientnet_embeddings.ipynb  # EfficientNet-B4 embedding extraction
├── outputs/
│   └── deep_features/models/
│       ├── best_hybrid_model_efficientnet_b4.pkl
│       ├── scaler_efficientnet_b4.pkl
│       ├── pca_efficientnet_b4.pkl
│       └── model_metadata_efficientnet_b4.json
├── ARCHITECTURE.md
├── PROJECT_CONTEXT.md
├── ECG_Interview_Report.md
└── README.md
```

---

## 9. Limitations (State These Proactively)

- Only 1,000 records — small for medical AI; may not generalize to diverse populations
- Simplified to 3 classes; real clinical ECG classification has 24+ distinct conditions
- No validation on independent clinical populations — tested on held-out portion of same dataset
- EfficientNet features not directly interpretable by cardiologists
- Not tested on pediatric patients, pacemaker wearers, or other edge cases
- This is a **clinical decision-support prototype, not a standalone diagnostic device**

---

## 10. SplitFed Extension (Mention If Asked)

The project has a federated learning extension (`splitfed_train.py`). Multiple simulated hospitals each hold private ECG records. Using SplitFed:
- Each hospital runs only the first half of EfficientNet-B4 locally
- Only intermediate activations (not raw ECG) are sent to a central server
- The server runs the second half of the model
- Client-side model weights are aggregated using FedAvg between rounds
- NoPeek loss is applied to make activations harder to invert back to raw ECG

See the dedicated SplitFed document for full details.

# ECG & IoT Security — AI Research Portfolio

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Federated Learning](https://img.shields.io/badge/Federated%20Learning-SplitFed-6C3483?style=for-the-badge)](https://en.wikipedia.org/wiki/Federated_learning)

**Three interconnected AI research projects: cardiac arrhythmia detection, IoT network intrusion detection, and privacy-preserving federated learning — built to production-grade standards.**

[ECG Classifier](#1-ecg-arrhythmia-classification) · [TON-IoT IDS](#2-ton-iot-network-intrusion-detection) · [SplitFed Privacy](#3-splitfed-federated-learning)

</div>

---

## Repository Structure

```
ECG-Healthcare-AI-Portfolio/
├── 01_ecg_arrhythmia/        # ECG cardiac arrhythmia classification
│   ├── src/                  # Core Python modules
│   ├── notebooks/            # Jupyter training notebooks
│   └── docs/                 # Architecture and interview guides
│
├── 02_ton_iot_ids/           # IoT network intrusion detection
│   ├── src/                  # Core Python modules
│   ├── notebooks/            # EDA → training pipeline notebooks
│   └── docs/                 # Architecture and reference docs
│
├── 03_splitfed_privacy/      # Privacy-preserving federated learning
│   ├── src/                  # SplitFed training implementations
│   └── docs/                 # Full technical explainer
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Projects at a Glance

| Project | Task | Best Model | Key Metric |
|---|---|---|---|
| [ECG Arrhythmia](#1-ecg-arrhythmia-classification) | 3-class cardiac classification | EfficientNet-B4 + LightGBM | **92% accuracy, 97.1% AUC** |
| [TON-IoT IDS](#2-ton-iot-network-intrusion-detection) | Binary + 10-class attack detection | Random Forest | **99.9% binary F1, 96.6% macro-F1** |
| [SplitFed](#3-splitfed-federated-learning) | Privacy-preserving distributed training | SplitFed + NoPeek | Federated extension of both above |

---

## 1. ECG Arrhythmia Classification

> **Classifies 12-lead ECG recordings into Normal, Arrhythmia, or Other cardiac conditions using a hybrid deep learning + gradient boosting pipeline.**

### The Problem

Cardiologists analyze ECGs manually — a time-consuming process prone to fatigue. An automated triage system that reliably flags arrhythmia cases could accelerate clinical workflows significantly.

### Dataset

| Property | Value |
|---|---|
| Source | PhysioNet / CinC Challenge 2020 |
| Records | 1,000 ECG recordings |
| Format | `.mat` (12-lead signal) + `.hea` (metadata) |
| Sampling rate | 500 Hz |
| Train / Test split | 800 / 200 records |

**Classes:**

| Label | Class | SNOMED-CT Code |
|---|---|---|
| 0 | Normal Sinus Rhythm | `426783006` |
| 1 | Arrhythmia (AFib / Tachycardias) | `164889003`, `164890007`, `426177001` |
| 2 | Other Cardiac Conditions | All other codes |

### Pipeline Architecture

```
12-Lead ECG (.mat + .hea)
        │
        ├── Bandpass filter (0.5–40 Hz) + z-score normalization
        │
        ├── CWT Scalogram (Leads I, II, V5 → 3-channel 224×224 image)
        │
        ├── Frozen EfficientNet-B4 → 1,792-dim embedding
        │
        ├── StandardScaler + PCA (30 components)
        │
        └── LightGBM Classifier → class + confidence + risk level
```

### Feature Engineering

**Handcrafted Clinical Features (17 dimensions):**

| Category | Features |
|---|---|
| Statistical | Mean, Std, Max, Min, Energy, ZCR, Skewness, Kurtosis |
| HRV | Heart Rate, Mean RR, SDNN, RMSSD, pNN50, RR Range, RR CV |
| Morphological | QRS Width Proxy (Mean, Std) |

**Deep Features (1,792 dimensions):**
- Continuous Wavelet Transform (complex Morlet wavelet, 0.5–40 Hz)
- 3-channel scalogram stacking: Lead I → R, Lead II → G, Lead V5 → B
- Frozen EfficientNet-B4 pretrained on ImageNet — global average pooling output

### Results

| Configuration | Test Accuracy | Macro-F1 | Weighted AUC | Arrhythmia Recall |
|---|---|---|---|---|
| Prototype (EfficientNet-B0, 300 records) | 88.33% | 80.00% | — | 91.3% |
| **Production (EfficientNet-B4, 1,000 records)** | **92.00%** | **89.52%** | **97.1%** | **95.6%** |

**Per-class (Production):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | — | 74.3% | — |
| **Arrhythmia** | — | **95.6%** | — |
| Other | — | 96.6% | — |

> **Why arrhythmia recall matters:** In clinical screening, a missed arrhythmia (false negative) can lead to stroke or cardiac arrest. The system is optimized to never miss an arrhythmia even at the cost of occasional false flags for review.

### Key Design Decisions

- **Why CWT scalograms?** Converts 1D ECG to a 2D time-frequency image — the QRS complex appears as high-frequency burst energy, AF as chaotic patterns. Image form enables use of powerful pretrained vision encoders.
- **Why frozen EfficientNet-B4?** 800 training records is too small for fine-tuning 19M parameters. Using it as a frozen feature extractor avoids overfitting entirely.
- **Why LightGBM?** Trains in seconds on 800 records, natively handles class imbalance, interpretable via SHAP — ideal for small medical datasets.

---

## 2. TON-IoT Network Intrusion Detection

> **Detects and classifies network attacks in IoT environments from raw network flow records, achieving near-perfect binary detection and 96.6% multi-class macro-F1 across 10 attack types.**

### The Problem

IoT devices generate constant network traffic. Most is benign. Attackers exploit IoT infrastructure for DDoS, ransomware delivery, credential theft, and lateral movement. This project builds an ML classifier that flags attack traffic and identifies the attack category from a single connection record.

### Dataset

| Property | Value |
|---|---|
| Source | UNSW Canberra Cyber Range Lab |
| Records | 211,044 labelled network flow records |
| Columns | 44 raw columns → 33 engineered features |
| Binary target | `label`: 0 = benign, 1 = attack |
| Multi-class target | `type`: 10 attack categories |
| Capture tool | Argus + Bro/Zeek network analyzers |

**Attack Taxonomy:**

| Type | MITRE Category | Description |
|---|---|---|
| `normal` | — | Legitimate IoT device traffic |
| `backdoor` | Persistence | Remote access / C2 channel |
| `ddos` | Impact | Distributed denial-of-service flood |
| `dos` | Impact | Single-source denial of service |
| `injection` | Execution | SQL / command injection |
| `mitm` | Collection | Man-in-the-middle via ARP spoofing |
| `password` | Credential Access | Brute-force / credential stuffing |
| `ransomware` | Impact | File encryption activity |
| `scanning` | Discovery | Network / port scanning |
| `xss` | Initial Access | Cross-site scripting traffic |

### Feature Engineering

**Columns Dropped:**

| Column(s) | Reason |
|---|---|
| `src_ip`, `dst_ip` | Lab-specific 192.168.x.x — not generalizable |
| `dns_query`, `http_uri`, `ssl_cipher`, etc. | Extreme cardinality — meaningless label encoding |
| `http_method`, `ssl_version`, etc. | Low predictive value |

**Transformations Applied:**

| Transform | Columns | Why |
|---|---|---|
| `log1p` | `duration`, `src_bytes`, `dst_bytes`, `missed_bytes`, `src_pkts`, `dst_pkts`, `src_ip_bytes`, `dst_ip_bytes` | Network volumes are power-law distributed — log compresses the tail |
| LabelEncoder | `proto`, `service`, `conn_state`, `weird_name` | Low-cardinality categoricals, fit on train only to prevent leakage |
| Boolean (T/F/- → 1/0) | `dns_AA`, `dns_RD`, `dns_RA`, `dns_rejected`, `ssl_resumed`, `ssl_established`, `weird_notice` | Binary flags with strong security signal |

**5 Derived Features Created:**

| Feature | Formula | Security Signal |
|---|---|---|
| `byte_ratio` | `src_bytes / (dst_bytes + 1)` | Backdoor: high dst (data to attacker); DDoS: high src (flood) |
| `avg_src_pkt_size` | `src_bytes / (src_pkts + 1)` | Tiny packets + many = SYN flood |
| `avg_dst_pkt_size` | `dst_bytes / (dst_pkts + 1)` | Same for destination direction |
| `is_well_known_src_port` | `src_port < 1024` | IoT devices rarely originate from privileged ports |
| `is_well_known_dst_port` | `dst_port < 1024` | Ports 22, 80, 443, 445, 3389 are most targeted |

### Results

**4 Models Compared (5-fold stratified cross-validation):**

| Model | Binary F1 | Binary AUC | Multi-class Macro-F1 | Multi-class Accuracy |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| **Random Forest** ✅ | **0.9993** | **1.0000** | **0.9658** | **98.88%** |
| XGBoost | — | — | — | — |
| LightGBM | — | — | — | — |

**Per-Class F1 (Multi-class, Random Forest):**

| backdoor | ddos | dos | injection | mitm | normal | password | ransomware | scanning | xss |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.98 | 0.99 | 0.97 | 0.76 | 1.00 | 0.99 | 1.00 | 0.99 | 0.98 |

> **Note:** MITM F1 is 0.76 due to severe class imbalance (~1,000 samples out of 211,044). All other classes exceed 0.97.

**Success Criteria vs Achieved:**

| Metric | Target | Achieved |
|---|---|---|
| Binary F1 (attack) | > 0.95 | **0.9993** |
| Binary AUC | > 0.98 | **1.0000** |
| Multi-class Macro-F1 | > 0.85 | **0.9658** |
| Multi-class Accuracy | > 0.90 | **98.88%** |

### Key Design Decisions

- **Why Random Forest over deep learning?** Network flow data is tabular. Tree ensembles are the established standard for tabular data — fast, interpretable, and no need for architecture engineering.
- **Why Macro-F1 over accuracy?** Macro-F1 weights all 10 attack types equally. A model predicting "normal" for everything would score high accuracy. Security systems must not tolerate missing rare but dangerous attacks.
- **Why SHAP?** Validates that the model uses meaningful features (`byte_ratio`, `conn_state_enc`, `log_src_bytes`) rather than spurious correlations.

---

## 3. SplitFed — Privacy-Preserving Federated Learning

> **Extends both the ECG and TON-IoT projects to a federated setting where raw data never leaves the organization that owns it — combining Federated Learning and Split Learning.**

### The Problem

Both ECG and TON-IoT projects train on centralized data. In practice:
- Hospitals cannot share patient ECG records (HIPAA/GDPR)
- Companies cannot share internal network traffic logs (competitive/legal risk)

**SplitFed enables collaborative model training across multiple organizations without any raw data leaving its origin.**

### Architecture

```
CLIENT SIDE                            SERVER SIDE
───────────────────────────────────    ──────────────────────────────────────
Raw ECG / Network Traffic (private)
       ↓
[Model Front Half]              ──→   [Model Back Half]
(EfficientNet-B4 blocks 0–4    smashed      (EfficientNet-B4 blocks 5–end
 or MLP 33→64 for TON-IoT)     data →        or MLP 64→32→2 for TON-IoT)
       ↑                        ←──          ↓
[Gradient update]           gradient    [Loss computed]

Round End: Client weights averaged via FedAvg across all clients
```

### Applied To:

| Dataset | Client Model | Server Model | Partitioning |
|---|---|---|---|
| ECG Healthcare | EfficientNet-B4 blocks 0–4 | EfficientNet-B4 blocks 5–end + head | IID + Non-IID Dirichlet α=0.5 |
| TON-IoT Network | MLP 33→64 (residual) | MLP 64→32→2 | Non-IID Dirichlet α=0.3 |

### Privacy Defences

| Defence | Mechanism | Trade-off |
|---|---|---|
| **NoPeek Loss** (recommended) | Distance correlation penalty on activations — makes them statistically decorrelated from raw input | Slight accuracy overhead |
| Gaussian Noise | Add calibrated noise to activations before transmission — related to differential privacy | Controlled accuracy reduction |
| 8-bit Quantization | Compress activations from float32 to int8 — 4× smaller, harder to invert | Negligible accuracy cost |

### Aggregation Strategies

| Strategy | Best For |
|---|---|
| **FedAvg** | IID data — straightforward averaging of all client weights |
| **FedProx** | Non-IID data — adds proximal penalty term to prevent local model drift |

### SplitFed Variants

| | SFLv1 | SFLv2 |
|---|---|---|
| Server model | Separate copy per client | Single shared model |
| Server FedAvg | Yes | No |
| Communication | Higher | Lower |
| Isolation | Better | Simpler |

### Reference Implementations

The `03_splitfed_privacy/src/` directory contains the original paper reference code (HAM10000 dermatology dataset) alongside the ECG and TON-IoT adaptations:

| File | Description |
|---|---|
| `FL_ResNet_HAM10000.py` | Standard Federated Learning baseline |
| `Normal_ResNet_HAM10000.py` | Centralized training baseline |
| `SL_ResNet_HAM10000.py` | Split Learning only |
| `SFLV1_ResNet_HAM10000.py` | SplitFed Variant 1 |
| `SFLV2_ResNet_HAM10000.py` | SplitFed Variant 2 |
| `splitfed_ecg_train.py` | SplitFed applied to ECG healthcare data |
| `splitfed_toniot_train.py` | SplitFed applied to TON-IoT network data |

---

## How the Three Projects Connect

```
┌─────────────────────────────────────────────────────────┐
│              CENTRALIZED BASELINES                        │
│                                                           │
│  ECG Arrhythmia Classification                           │
│  ▸ 92% accuracy · 97.1% AUC · 95.6% arrhythmia recall   │
│                                                           │
│  TON-IoT Network Intrusion Detection                      │
│  ▸ 99.9% binary F1 · 96.6% multi-class macro-F1          │
└──────────────────────┬──────────────────────────────────┘
                       │  Extended by
                       ▼
┌─────────────────────────────────────────────────────────┐
│           PRIVACY-PRESERVING FEDERATED EXTENSION         │
│                                                           │
│  SplitFed — Multiple organizations, zero raw data shared │
│  ▸ Split model at cut layer                              │
│  ▸ Send only intermediate activations (smashed data)     │
│  ▸ Aggregate client weights with FedAvg/FedProx          │
│  ▸ NoPeek loss prevents activation inversion attacks     │
└─────────────────────────────────────────────────────────┘
```

Both centralized models serve as performance upper bounds. SplitFed experiments quantify the **privacy-accuracy trade-off**: how much performance is sacrificed when no raw data is ever shared.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Signal processing | `pywavelets`, `scipy`, `numpy` |
| Deep learning | `PyTorch`, `torchvision`, `timm` (EfficientNet-B4) |
| Classical ML | `scikit-learn`, `lightgbm`, `xgboost` |
| Explainability | `shap` |
| Visualization | `plotly`, `dash`, `matplotlib`, `seaborn` |
| Data | `pandas`, `scipy.io` (MATLAB reader) |
| Federated | Custom SplitFed implementation + `torch.distributed` |

---

## Installation

```bash
git clone https://github.com/Kshitiz-Khandelwal/ECG_Proerp_final_Repo_with-evrything.git
cd ECG_Proerp_final_Repo_with-evrything

pip install -r requirements.txt
```

### Running ECG Pipeline

```bash
cd 01_ecg_arrhythmia

# Step 1: Generate CWT scalograms (run notebook 03)
jupyter notebook notebooks/03_preprocessing_and_scalograms.ipynb

# Step 2: Extract EfficientNet-B4 embeddings (run notebook 04)
jupyter notebook notebooks/04_efficientnet_embeddings.ipynb

# Step 3: Train LightGBM classifier (run notebook 05)
jupyter notebook notebooks/05_hybrid_feature_training.ipynb

# Step 4: Run predictions
python predict.py --record /path/to/record

# Step 5: Launch dashboard
python dashboard.py
```

### Running TON-IoT Pipeline

```bash
cd 02_ton_iot_ids

# Run the full notebook sequence
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_binary_classification.ipynb
jupyter notebook notebooks/04_multiclass_classification.ipynb
jupyter notebook notebooks/05_model_comparison_and_report.ipynb
```

### Running SplitFed

```bash
cd 03_splitfed_privacy/src

# SplitFed on ECG data
python splitfed_ecg_train.py

# SplitFed on TON-IoT data
python splitfed_toniot_train.py
```

---

## Documentation

Each project has a dedicated complete document for presentation and reference:

| Document | Description |
|---|---|
| [`01_ecg_arrhythmia/docs/HEALTHCARE_ECG_COMPLETE_DOCUMENT.md`](01_ecg_arrhythmia/docs/HEALTHCARE_ECG_COMPLETE_DOCUMENT.md) | Full ECG project reference — pipeline, features, results, API signatures |
| [`02_ton_iot_ids/docs/TON_IOT_COMPLETE_DOCUMENT.md`](02_ton_iot_ids/docs/TON_IOT_COMPLETE_DOCUMENT.md) | Full TON-IoT reference — feature engineering, models, results, limitations |
| [`03_splitfed_privacy/docs/SPLITFED_COMPLETE_DOCUMENT.md`](03_splitfed_privacy/docs/SPLITFED_COMPLETE_DOCUMENT.md) | Full SplitFed reference — FL vs SplitFed, privacy defences, variants |

---

## Author

**Kshitiz Khandelwal**

*AI/ML Research — Healthcare & Cybersecurity Applications*

[![GitHub](https://img.shields.io/badge/GitHub-Kshitiz--Khandelwal-181717?style=flat-square&logo=github)](https://github.com/Kshitiz-Khandelwal)

---

## Disclaimer

The ECG classification system is a **research prototype and academic project**. It is not validated for clinical use, has not received regulatory approval, and must not be used as a standalone diagnostic tool. All results are on academic benchmark datasets.

The TON-IoT system is a **research prototype**, not a production intrusion detection system.

# TON-IoT Network Intrusion Detection — Complete Project Document
> Compiled reference for presentation, viva, and interviews. All information drawn from actual project files.

---

## 1. What This Project Is

A machine learning pipeline trained on 211,044 labelled network flow records from a simulated smart home IoT environment. Given a single network connection record, the model automatically determines:
1. **Binary**: Is this traffic benign or an attack?
2. **Multi-class**: If it is an attack, which type (out of 10 categories)?

**One-liner for interviews:**
> *"I built a machine learning pipeline on a 211,000-record IoT network traffic dataset from UNSW Canberra to detect and classify network attacks. I applied log transforms to fix skewed byte counts, label-encoded categorical protocol fields, and created 5 derived features including traffic asymmetry ratio and average packet size. I trained and compared 4 models with 5-fold cross-validation. Random Forest performed best — 99.9% F1 on binary attack detection and 96.6% macro-F1 across 10 attack types. I used SHAP to verify the model was relying on meaningful features like connection state and traffic asymmetry, not spurious patterns."*

---

## 2. Dataset

| Property | Value |
|---|---|
| Name | TON_IoT Network Dataset |
| Source | UNSW Canberra Cyber Range Lab |
| Size | 211,044 records x 44 columns |
| Binary target | `label`: 0 = benign, 1 = attack |
| Multi-class target | `type`: which attack type (10 categories) |
| Capture tools | Argus + Bro/Zeek network analyzers |

Data was captured in a real lab with actual IoT hardware. Attacks were deliberately injected to generate labelled traffic.

### The 10 Attack Classes

| Type | What It Is | MITRE Category |
|---|---|---|
| `normal` | Normal IoT device traffic | — |
| `backdoor` | Remote access / C2 channel via backdoor | Persistence |
| `ddos` | Distributed denial-of-service flood | Impact |
| `dos` | Single-source denial of service | Impact |
| `injection` | SQL or command injection | Execution |
| `mitm` | Man-in-the-middle via ARP spoofing | Collection |
| `password` | Brute-force / credential stuffing | Credential Access |
| `ransomware` | File encryption activity | Impact |
| `scanning` | Network/port scanning | Discovery |
| `xss` | Cross-site scripting traffic | Initial Access |

---

## 3. Pipeline Architecture

```
Raw CSV (211,044 rows x 44 columns)
    |
    |---> Replace '-' placeholders with NaN
    |---> Drop irrelevant columns (IPs, high-cardinality strings)
    |---> Fill numeric NaN with column median (fit on train only)
    |---> Fill categorical NaN with 'unknown'
    |---> Boolean encoding (7 columns: T/F/- → 1/0)
    |---> log1p transform (8 columns: bytes, packets, duration)
    |---> LabelEncoder (4 columns, fit on train only)
    |---> Create 5 derived features
    |---> StandardScaler (fit on train only)
    |---> Stratified 80/20 train/test split
    |
    v
[ 5-fold Stratified Cross-Validation ]
[ 4 Models Trained and Compared ]
    |
    v
[ Best Model Selected: Random Forest ]
    |
    |---> Binary classification (benign / attack)
    └---> Multi-class classification (10 attack types)
```

---

## 4. Feature Engineering

### Columns Dropped and Why

| Column | Reason Dropped |
|---|---|
| `src_ip`, `dst_ip` | Lab-specific 192.168.x.x ranges — model would fail on any other network |
| `dns_query`, `http_uri`, `http_user_agent`, `ssl_cipher`, `ssl_subject`, `ssl_issuer` | Extreme cardinality — thousands of unique values create meaningless integer codes |
| `http_method`, `http_version`, `http_orig_mime_types`, `http_resp_mime_types`, `ssl_version` | Low predictive value, complex to encode cleanly |

### log1p Transform — Applied to 8 Columns

Columns: `duration`, `src_bytes`, `dst_bytes`, `missed_bytes`, `src_pkts`, `dst_pkts`, `src_ip_bytes`, `dst_ip_bytes`

**Why**: Network traffic volumes are extremely right-skewed. A DDoS can send millions of bytes; normal IoT traffic sends a few hundred. Without transformation, extreme values dominate tree splits. `log1p` (log of value + 1) compresses the range while preserving order and handling zeros.

### Label Encoding — 4 Categorical Columns

`proto` (tcp/udp/icmp), `service` (http/dns/smtp/etc.), `conn_state` (SF/REJ/S0/etc.), `weird_name`

**Why**: Low-to-medium cardinality (proto: ~3 values, conn_state: ~12). Tree models handle integer-encoded categories efficiently. LabelEncoder fit on train only to prevent data leakage.

### Boolean Encoding — 7 Flag Columns

`dns_AA`, `dns_RD`, `dns_RA`, `dns_rejected`, `ssl_resumed`, `ssl_established`, `weird_notice` → converted from T/F/- strings to 1/0

Each carries real security signal:
- `dns_rejected`: rejected DNS queries can indicate DNS tunneling
- `ssl_established = F`: SSL handshake failed — may indicate scanning or MITM
- `weird_notice`: Zeek flagged something anomalous on this connection

### 5 Derived Features (Created From Raw Columns)

| Feature | Formula | Why It Matters |
|---|---|---|
| `byte_ratio` | `src_bytes / (dst_bytes + 1)` | Traffic asymmetry — backdoor sessions have high dst_bytes (data going to attacker); DDoS has high src_bytes |
| `avg_src_pkt_size` | `src_bytes / (src_pkts + 1)` | Very small packets + many = SYN flood; large packets = actual data transfer |
| `avg_dst_pkt_size` | `dst_bytes / (dst_pkts + 1)` | Same for destination direction |
| `is_well_known_src_port` | `int(src_port < 1024)` | Normal IoT devices don't usually originate from privileged ports |
| `is_well_known_dst_port` | `int(dst_port < 1024)` | Ports 22, 80, 443, 445, 3389 are most targeted |

**Total features after engineering: 33**

---

## 5. The 4 Models Trained

| Model | Binary Test F1 | Binary Test AUC | Multi-class Macro-F1 | Multi-class Accuracy |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| **Random Forest** | **0.9993** | **1.0000** | **0.9658** | **98.88%** |
| XGBoost | — | — | — |
| LightGBM | — | — | — |

**Best model: Random Forest**

### Per-Class F1 (Multi-class, Random Forest)

| Class | F1 Score |
|---|---|
| backdoor | 1.00 |
| ddos | 0.98 |
| dos | 0.99 |
| injection | 0.97 |
| **mitm** | **0.76** (weakest — severe class imbalance) |
| normal | 1.00 |
| password | 0.99 |
| ransomware | 1.00 |
| scanning | 0.99 |
| xss | 0.98 |

---

## 6. Why These Choices

**Why Random Forest over deep learning?**
> Network flow data is tabular — rows of numbers. Neural networks are built for images, text, sequences. Tree ensembles are the standard for tabular data: fast to train, handle imbalance with class weights, and interpretable via feature importance. Random Forest achieved 99.9% binary F1 — there was no reason to add deep learning complexity.

**Why Macro-F1 as primary metric (not accuracy)?**
> The dataset is imbalanced — normal traffic is a large class. A model predicting "normal" for everything would score high accuracy. Macro-F1 averages F1 equally across all 10 classes. If the model is bad at detecting MITM (0.5% of data), macro-F1 punishes that. In security, missing ransomware is just as dangerous as missing DDoS.

**Why does MITM have the lowest F1 (0.76)?**
> MITM represents only ~0.5% of 211,044 records — roughly 1,000 examples. Even with class weighting there aren't enough examples for the model to reliably learn MITM patterns. Real solution: collect more MITM examples or build a specialized MITM detector.

**Why SHAP?**
> To confirm the model is learning real patterns. `byte_ratio`, `conn_state_enc`, and `log_src_bytes` consistently appear as top SHAP features — which makes intuitive sense for network security. SHAP makes results explainable to a security analyst.

**Why 5-fold cross-validation?**
> One train/test split can be lucky. 5-fold means every record is tested at least once across 5 different splits — gives a reliable estimate of generalization.

---

## 7. Results Summary

| Metric | Target | Achieved |
|---|---|---|
| Binary Test F1 (attack) | > 0.95 | **0.9993** |
| Binary Test AUC | > 0.98 | **1.0000** |
| Multi-Class Test Macro-F1 | > 0.85 | **0.9658** |
| Multi-Class Test Accuracy | > 0.90 | **98.88%** |
| All notebooks run without error | Yes | Yes |
| All artifacts saved | Yes | Yes |

---

## 8. Project File Structure

```
ton-iot-project/
├── config.py                         # All configuration values
├── splitfed_toniot_train.py          # SplitFed training loop for TON-IoT
├── splitfed_toniot_config.py         # SplitFed configuration
├── requirements.txt
├── src/
│   ├── data_loader.py                # Load CSV, apply MAX_ROWS sampling
│   ├── feature_engineering.py        # Drop, impute, encode, transform, derive
│   ├── preprocessing.py              # StandardScaler fit/transform wrappers
│   ├── train_model.py                # Cross-validation, evaluation, model saving
│   └── predictor.py                  # Load artifacts, run inference on new data
├── scripts/
│   └── validate_all.py               # Check artifact existence and hash integrity
├── notebooks/                        # Jupyter notebooks for EDA and training
├── outputs/                          # Saved model artifacts
├── tests/
│   └── test_predictor.py             # Integration tests for predictor
├── ARCHITECTURE.md
├── PROJECT_CONTEXT.md
├── TON_IoT_Interview_Report.md
├── TON_IoT_Technical_Resource.md
└── README.md
```

### Saved Artifacts (outputs/)

| Artifact | Purpose |
|---|---|
| `best_binary_model.pkl` | Final binary RandomForestClassifier |
| `binary_model_metadata.json` | Provenance + metrics + feature hash |
| `best_multiclass_model.pkl` | Final multi-class RandomForestClassifier |
| `multiclass_model_metadata.json` | Provenance + metrics + feature hash |
| `feature_list.pkl` | Exact ordered feature column list |
| `label_encoders.pkl` | Dict of fitted LabelEncoder objects |
| `scaler.pkl` | Fitted StandardScaler |
| `feature_metadata.json` | Feature count, encoding summary, hash |

---

## 9. Key API Signatures

### `src/data_loader.py`
```python
def load_raw_data(data_path: str, max_rows: int | None = None) -> pd.DataFrame
```

### `src/feature_engineering.py`
```python
def engineer_features(df: pd.DataFrame, fit: bool = True,
                       label_encoders: dict | None = None,
                       scaler=None) -> tuple[pd.DataFrame, dict, scaler]
```

### `src/train_model.py`
```python
def run_cv_evaluation(model, X_train, y_train, cv, scoring: str) -> dict
def evaluate_on_test(model, X_test, y_test, task: str) -> dict
def save_model(model, path: str) -> None
```

### `src/predictor.py`
```python
def load_artifacts(models_dir: str) -> dict
def predict_binary(features: pd.DataFrame, artifacts: dict) -> dict
def predict_multiclass(features: pd.DataFrame, artifacts: dict) -> dict
```

---

## 10. Limitations (State These Proactively)

- Data is from a **simulated lab**, not a real production network — may not generalize to different network topologies
- Lab IP addresses were dropped precisely because they are not generalizable
- **MITM class is weak** (F1 0.76) due to severe class imbalance
- **No temporal modeling** — each connection treated as independent; real attacks happen in sequences (scan → exploit → backdoor), which this model ignores
- This is a **research prototype**, not a production IDS. Not a replacement for Snort or Suricata.

---

## 11. SplitFed Extension (Mention If Asked)

The project has a federated learning extension (`splitfed_toniot_train.py`). Multiple simulated company network sites each hold private traffic logs. Using SplitFed:
- Each site runs a small MLP locally (33 input features → 64-dimensional activation)
- Only the 64-dim bottleneck activation (not raw traffic) is sent to the server
- The server runs the second MLP half (64 → 32 → 2 output classes)
- Non-IID Dirichlet (alpha=0.3) partition — one client might see mostly scanning, another mostly DDoS
- Client-side models are aggregated with FedAvg between rounds

See the dedicated SplitFed document for full details.

# TON-IoT Network Intrusion Detection | Interview Study Guide

---

## The Problem in Plain English

IoT devices — smart home cameras, temperature sensors, industrial controllers — are constantly sending network traffic. Most of it is normal. But attackers can also send traffic that looks like it comes from these devices to scan networks, flood servers, steal credentials, or deploy ransomware.

The question: **given a single network connection record, can a model automatically tell whether it's legitimate traffic or an attack — and which type of attack?**

That's exactly what this project does, using a dataset of 211,044 labelled network flow records from a simulated smart home IoT environment built by UNSW Canberra.

---

## The Dataset

| Property | Value |
|---|---|
| Name | TON_IoT Network Dataset |
| Source | UNSW Canberra Cyber Range Lab |
| Size | 211,044 records × 44 columns |
| Binary target | `label`: 0 = benign, 1 = attack |
| Multi-class target | `type`: which attack type (10 categories) |
| Capture tools | Argus + Bro/Zeek network analyzers |

The data was captured in a real lab with actual IoT hardware. Attacks were deliberately injected to generate labelled attack traffic.

---

## The 10 Classes

| Type | What It Is | MITRE Category |
|---|---|---|
| `normal` | Normal IoT traffic | — |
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

## Feature Engineering — The Most Important Part

Raw data has 44 columns. Not all are usable. Here's what was done with each type:

### Columns Dropped and Why

| Column | Reason Dropped |
|---|---|
| `src_ip`, `dst_ip` | Lab-specific IP ranges (192.168.x.x). A model that learns these IPs will fail on any other network. |
| `dns_query`, `http_uri`, `http_user_agent`, `ssl_cipher`, `ssl_subject`, `ssl_issuer` | Extreme cardinality — thousands of unique values. Label-encoding thousands of DNS queries creates meaningless integers. |
| `http_method`, `http_version`, `http_orig_mime_types`, `http_resp_mime_types`, `ssl_version` | Low predictive value, complex to encode cleanly. |

### log1p Transform — Applied to 8 Columns

`duration`, `src_bytes`, `dst_bytes`, `missed_bytes`, `src_pkts`, `dst_pkts`, `src_ip_bytes`, `dst_ip_bytes`

**Why**: Network traffic volumes are extremely right-skewed. A DDoS attack can send millions of bytes in one connection; normal IoT traffic sends a few hundred. Without transformation, these extreme values dominate tree split decisions. `log1p` (log of value + 1) compresses the range while preserving order and handling zeros.

### Label Encoding — 4 Categorical Columns

`proto` (tcp/udp/icmp), `service` (http/dns/smtp/etc.), `conn_state` (SF/REJ/S0/RSTO/etc.), `weird_name`

**Why**: These have low-to-medium cardinality (proto: ~3 values, conn_state: ~12 values). Tree-based models handle integer-encoded categories efficiently. LabelEncoder was fit on training data only to prevent data leakage.

### Boolean Encoding — 7 Flag Columns

`dns_AA`, `dns_RD`, `dns_RA`, `dns_rejected`, `ssl_resumed`, `ssl_established`, `weird_notice`

**Why**: These are stored as `T`/`F`/`-` strings. Converted to 1/0. Each carries real security signal:
- `dns_rejected`: rejected DNS queries can indicate DNS tunneling
- `ssl_established = F`: SSL handshake failed — may indicate scanning or MITM
- `weird_notice`: Zeek flagged something anomalous on this connection

### 5 Derived Features (The Interesting Part)

These are features you created that didn't exist in the raw data:

**`byte_ratio` = `src_bytes / (dst_bytes + 1)`**
Measures traffic asymmetry. Backdoor/C2 sessions send a lot of data *to* the attacker (high dst_bytes → low ratio). DDoS sends a flood *from* the attacker (high src_bytes → high ratio). Normal IoT traffic is roughly balanced.

**`avg_src_pkt_size` = `src_bytes / (src_pkts + 1)`**
Average bytes per source packet. Very small packets (few bytes each, many packets) = SYN flood. Large packets = actual data transfer.

**`avg_dst_pkt_size` = `dst_bytes / (dst_pkts + 1)`**
Same for destination direction.

**`is_well_known_src_port` = `int(src_port < 1024)`**
Ports below 1024 are privileged system ports. Normal IoT devices don't usually originate from privileged ports.

**`is_well_known_dst_port` = `int(dst_port < 1024)`**
Ports 22 (SSH), 80 (HTTP), 443 (HTTPS), 445 (SMB), 3389 (RDP) are the most targeted ports in the dataset.

**Total features after engineering: 33**

---

## The Pipeline

1. Load `train_test_network.csv` (211,044 rows × 44 columns)
2. Replace `-` placeholders with `NaN`
3. Drop irrelevant columns (IPs, high-cardinality strings)
4. Fill numeric NaN with column median (fit on train only)
5. Fill categorical NaN with `"unknown"`
6. Apply boolean encoding (7 columns)
7. Apply log1p transform (8 columns)
8. Apply LabelEncoder (4 columns, fit on train only)
9. Create 5 derived features
10. StandardScaler (fit on train only, transform both train and test)
11. Stratified 80/20 train/test split
12. 5-fold stratified cross-validation + held-out test evaluation
13. Train 4 models, compare, select best

---

## The 4 Models and Results

| Model | Binary Test F1 | Binary Test AUC | Multi-class Macro-F1 | Multi-class Accuracy |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| Random Forest | **0.9993** | **1.0000** | **0.9658** | **98.88%** |
| XGBoost | — | — | — | — |
| LightGBM | — | — | — | — |

**Best model: Random Forest** (by held-out F1 on attack class for binary, Macro-F1 for multi-class)

### Per-Class F1 (Multi-class, Random Forest)
`backdoor`: 1.00 | `ddos`: 0.98 | `dos`: 0.99 | `injection`: 0.97 | `mitm`: **0.76** | `normal`: 1.00 | `password`: 0.99 | `ransomware`: 1.00 | `scanning`: 0.99 | `xss`: 0.98

---

## Why These Choices

**Why Random Forest over deep learning?**
Network flow data is tabular — rows of numbers. Neural networks are built for images, text, sequences. Tree ensembles are the standard for tabular data: fast to train, handle imbalance with class weights, and interpretable via feature importance. There was no reason to add deep learning complexity when Random Forest achieved 99.9% binary F1.

**Why Macro-F1 as primary metric (not accuracy)?**
The dataset is imbalanced — normal traffic is a large class. A model predicting "normal" for everything would score high accuracy. Macro-F1 averages F1 equally across all 10 classes. If the model is bad at detecting MITM (0.5% of data), macro-F1 punishes that. In a security system, missing ransomware is just as dangerous as missing DDoS.

**Why does MITM have the lowest F1 (0.76)?**
MITM represents only ~0.5% of 211,044 records — roughly 1,000 examples. Even with class weighting there aren't enough examples for the model to reliably learn MITM patterns. It's a known class imbalance problem. Real solution: collect more MITM examples or build a specialized MITM detector.

**Why SHAP?**
To confirm the model is learning real patterns, not spurious correlations. `byte_ratio`, `conn_state_enc`, and `log_src_bytes` consistently appear as top features — which makes intuitive sense. SHAP also makes results explainable to a security analyst: "this was flagged because byte_ratio is 847 (extremely asymmetric traffic)."

**Why 5-fold cross-validation?**
One train/test split can be lucky. 5-fold means every record is tested at least once across 5 different splits. The CV score gives a reliable estimate of how the model generalizes.

---

## Limitations — Say These Proactively

- Data is from a **simulated lab**, not a real production network — may not generalize to different network topologies or real attack traffic
- Lab IP addresses were dropped precisely because they're not generalizable
- **MITM class is weak** (F1 0.76) due to severe class imbalance
- **No temporal modeling** — each connection is treated as independent. Real attacks often happen in sequences (scan → exploit → backdoor), which this model ignores
- This is a **research prototype**, not a production IDS. Don't deploy it as a replacement for Snort or Suricata.

---

## One-Paragraph Explanation for the Interview

> *"I built a machine learning pipeline on a 211,000-record IoT network traffic dataset from UNSW Canberra to detect and classify network attacks. The raw data had 44 columns — I dropped lab-specific IP addresses and high-cardinality strings, applied log transforms to fix skewed byte and packet counts, label-encoded categorical protocol fields, and created 5 derived features including traffic asymmetry ratio and average packet size. I trained and compared 4 models with 5-fold cross-validation. Random Forest performed best — 99.9% F1 on binary attack detection and 96.6% macro-F1 across 10 attack types. I also used SHAP to verify the model was relying on meaningful features like connection state and traffic asymmetry, not spurious patterns."*

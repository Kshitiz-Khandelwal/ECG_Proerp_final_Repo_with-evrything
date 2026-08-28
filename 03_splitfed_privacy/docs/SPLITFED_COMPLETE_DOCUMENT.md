# SplitFed (Federated Learning + Split Learning) — Complete Project Document
> Compiled reference for presentation, viva, and interviews. All information drawn from actual project files.

---

## 1. What This Project Is

SplitFed is a **privacy-preserving distributed training framework** that bridges two projects — the ECG Healthcare classifier and the TON-IoT Network Intrusion Detector — into a federated setting where raw data never leaves the organization that owns it.

**One-liner for interviews:**
> *"I'm extending both the ECG and TON-IoT projects with SplitFed — a privacy-preserving training framework that combines Federated Learning and Split Learning. Multiple clients, each holding private data, run the first half of the model locally and send only the intermediate activations — not raw data — to a central server. Client-side models are aggregated using FedAvg between rounds. For ECG, the split is at EfficientNet-B4's mid-blocks. For TON-IoT, it's a small MLP with a 64-dimensional bottleneck. I'm also implementing NoPeek loss as a privacy defence against activation inversion attacks."*

---

## 2. Why This Project Exists

Both the ECG and TON-IoT projects train on centralized datasets. But in the real world:
- **Hospital A** cannot send patient ECG records to Hospital B — HIPAA/GDPR prohibit it
- **Company A** cannot send its internal network traffic logs to a shared server — competitive and security risk

But **more data = better models**. If 10 hospitals each have 500 ECG records, a model trained on all 5,000 combined would be far better than any one hospital's model. How do you get the benefit of joint training without sharing raw data?

**Answer: Federated Learning. And SplitFed takes that a step further.**

---

## 3. Step-by-Step: From FL to SplitFed

### Step 1 — Standard Federated Learning (FedAvg)

1. Each **client** (hospital / company) has its own private data and trains a local copy of the full model
2. Instead of sending data, clients send their **model weights** to a central server
3. The server averages all weights (**FedAvg = Federated Averaging**)
4. The averaged global model is sent back to all clients
5. Repeat for multiple rounds

- **What's shared**: model weights (not raw data)
- **What stays private**: raw data, never leaves the client

**The Problem with Standard FL for Large Models:**
EfficientNet-B4 has 19 million parameters. Training a full copy on a simulated IoT device or hospital edge server with limited compute is expensive. Transmitting 19M parameters every round is also a lot of communication.

---

### Step 2 — Split Learning

The model is cut into two parts at a "cut layer":

```
CLIENT SIDE                          SERVER SIDE
-----------                          -----------
Raw ECG →
[EfficientNet blocks 0-4]    →   [EfficientNet blocks 5-end]
   (client runs this)         →      (server runs this)
                              →
Activation at cut point -----→    Continue forward pass
(called "smashed data")            Compute loss
                              <----  Send gradient back
Client updates its weights          Server updates its weights
```

- **What's shared**: the intermediate activation tensor at the cut point (not raw data, not full weights)
- **What stays private**: raw ECG/traffic data, client-side model weights

**Why This Helps:**
- Client only runs half the model → much less compute on the client device
- Only the cut-layer activation is transmitted → much less data than full model weights

---

### Step 3 — SplitFed = Split Learning + Federated Learning

With multiple clients:
- Each client runs its own client-side model and sends activations to the server
- The server runs a single server-side model, computes loss, sends gradients back
- At the end of each round, the **client-side models are aggregated using FedAvg**
- The server-side model stays on the server

**Two Variants:**

| | SFLv1 | SFLv2 |
|---|---|---|
| Server model | One separate copy per client | Single shared server model |
| Server FedAvg | Yes — server models aggregated too | No — one server model for all |
| Communication cost | Higher | Lower |
| Best for | More isolation between clients | Simpler, faster |

---

## 4. Application to Each Dataset

### For ECG (Healthcare)

| Property | Value |
|---|---|
| Client model | EfficientNet-B4 blocks 0–4 (feature extraction half) |
| Server model | EfficientNet-B4 blocks 5–end + neural classification head |
| Clients | Each simulated hospital with a private subset of 1,000 ECG records |
| IID partition | Each client gets balanced class distribution (33% Normal, 33% Arrhythmia, 33% Other) |
| Non-IID partition | Dirichlet (alpha=0.5) — one hospital might see 60% arrhythmia, another sees 10% |

Code: `splitfed_train.py`, `splitfed_config.py`

---

### For TON-IoT (Network Security)

| Property | Value |
|---|---|
| Client model | Small MLP: 33 input features → 64-dimensional bottleneck activation (with residual skip connection) |
| Server model | Small MLP continuation: 64 → 32 → 2 output classes |
| Clients | Each simulated company/network site with a different mix of attack types |
| Non-IID partition | Dirichlet (alpha=0.3) — one client might see mostly scanning, another mostly DDoS |

Code: `splitfed_toniot_train.py`, `splitfed_toniot_config.py`

---

## 5. Cut Layer Selection — Why It Matters

Where you cut the model is an important design decision with real trade-offs:

| Earlier cut layer | Later cut layer |
|---|---|
| Client does less computation | Client does more computation |
| Smaller activation tensor → less communication | Larger activation tensor → more communication |
| Activation looks more like raw input → **privacy risk** | Activation is more abstract → **more private** |

For healthcare (ECG), lean toward a **later cut** — better privacy is worth the extra communication.

---

## 6. Privacy Defences Against Activation Inversion

**Important**: sending activations to the server is NOT perfectly private. A malicious server can sometimes reconstruct the original ECG signal from activations using model inversion attacks.

Three defences were designed:

### Defence 1: NoPeek Loss (Recommended)

Add a penalty term during client-side training that **decorrelates** the activations from the raw input. Uses **distance correlation** — a measure of statistical dependence. The goal: minimize correlation between raw ECG and activations without hurting classification accuracy.

### Defence 2: Gaussian Noise on Activations

Before sending activations to the server, add small calibrated Gaussian noise. The server gets a slightly corrupted version — good enough to compute useful gradients, but harder to invert. Related to differential privacy.

### Defence 3: 8-Bit Quantization of Activations

Compress activations from 32-bit floats to 8-bit integers before "transmission":
- Reduces communication size by 4x
- Makes reconstruction slightly harder (information lost in quantization)
- Negligible accuracy cost if noise level is small

---

## 7. Aggregation: FedAvg vs FedProx

**FedAvg** works well when all clients have similar data distributions (IID). When clients have very different data (Non-IID), FedAvg can cause the global model to oscillate — each client pulls weights strongly toward its own skewed distribution.

**FedProx** adds a **proximal penalty** during each client's local training — a regularization term that keeps the local model from drifting too far from the current global model. More stable on Non-IID data.

For both ECG (different patient populations per hospital) and TON-IoT (different attack mixes per network site), FedProx is the better aggregation choice.

---

## 8. IID vs Non-IID Partitioning

**IID (Independent and Identically Distributed)**: Every client gets roughly the same class distribution — e.g., each hospital gets 33% Normal, 33% Arrhythmia, 33% Other. Unrealistic but a useful baseline.

**Non-IID Dirichlet(alpha)**: Uses a Dirichlet distribution to give each client a skewed class distribution. Lower alpha = more skewed:

| Alpha | Skew Level |
|---|---|
| 1.0 | Roughly IID |
| 0.5 | Moderately skewed (one hospital sees 60% arrhythmia) |
| 0.3 | Strongly skewed (realistic for real hospital populations) |
| 0.1 | Extreme skew |

---

## 9. Project File Structure

```
SplitFed-When-Federated-Learning-Meets-Split-Learning-main/
├── SplitFed_Interview_Report.md          # Interview study guide
├── implementation_plan_improved.md       # Detailed implementation plan
└── SplitFed-When-Federated-Learning-Meets-Split-Learning-main/
    ├── FL_ResNet_HAM10000.py             # Standard Federated Learning baseline
    ├── Normal_ResNet_HAM10000.py         # Centralized baseline
    ├── SL_ResNet_HAM10000.py             # Split Learning only
    ├── SFLV1_ResNet_HAM10000.py          # SplitFed variant 1
    └── SFLV2_ResNet_HAM10000.py          # SplitFed variant 2

healthcare project/
├── splitfed_train.py                     # SplitFed training loop for ECG
└── splitfed_config.py                    # SplitFed configuration for ECG

ton-iot-project/
├── splitfed_toniot_train.py              # SplitFed training loop for TON-IoT
└── splitfed_toniot_config.py             # SplitFed configuration for TON-IoT
```

---

## 10. Key Concepts — Definitions You Must Know

| Term | One-Line Definition |
|---|---|
| Federated Learning | Train a shared model without sharing raw data — clients share weights, not data |
| Split Learning | Split a model at a cut layer — client runs one half, server runs the other |
| SplitFed | Combine both: multiple clients do split learning, client-side models are FedAveraged |
| Smashed data | The intermediate activation at the cut layer — what the client "sends" to the server |
| FedAvg | Simple average of all client weights to produce the global model |
| FedProx | FedAvg with a proximal penalty term during local training — more stable on Non-IID |
| IID | Each client has the same class distribution |
| Non-IID Dirichlet | Each client has a skewed class distribution (more realistic) |
| NoPeek loss | Distance correlation penalty that makes activations harder to invert back to raw input |
| Cut layer | The layer in the model where it is split between client and server |

---

## 11. Current Status (Be Honest About This)

The architecture, data partitioning, and training loop are defined. The code files exist (`splitfed_train.py`, `splitfed_toniot_train.py`, configs). The full comparison experiments (centralized vs FL vs SFL IID vs SFL Non-IID) are still being completed.

**How to say this in an interview:**
> *"I've designed the full SplitFed architecture for both datasets and implemented the training loop. I'm still running the experiments to compare centralized vs federated performance across IID and Non-IID conditions. The goal is to quantify the privacy-accuracy trade-off — how much accuracy do you lose when no raw data is shared?"*

---

## 12. How The Three Projects Relate

```
ECG HEALTHCARE PROJECT
(Centralized baseline — 92% accuracy, 97.1% AUC)
    |
    |--- Extended by ---> SplitFed (ECG)
                          Multiple hospitals, each with private ECG records
                          Split at EfficientNet-B4 mid-blocks
                          Quantifies: how much accuracy is lost for privacy?

TON-IoT NETWORK SECURITY PROJECT
(Centralized baseline — 99.9% F1 binary, 96.6% macro-F1 multi-class)
    |
    |--- Extended by ---> SplitFed (TON-IoT)
                          Multiple company networks, each with private traffic logs
                          Split at 64-dim MLP bottleneck
                          Quantifies: federated intrusion detection without sharing logs
```

Together, the three projects demonstrate a complete ML research pipeline: centralized baseline → federated privacy-preserving extension — across two completely different domains (healthcare and cybersecurity).

# SplitFed (Federated Learning + Split Learning) | Interview Study Guide

---

## Why This Project Exists — The Core Problem

Both the ECG and TON-IoT projects train models on centralized datasets. But in the real world:
- **Hospital A** can't send patient ECG records to Hospital B — HIPAA/GDPR prohibit it
- **Company A** can't send its internal network traffic logs to a shared server — competitive and security risk

But **more data = better models**. If 10 hospitals each have 500 ECG records, a model trained on all 5,000 records combined would be far better than any one hospital's model. How do you get the benefit of joint training without sharing raw data?

**Answer: Federated Learning.** And SplitFed takes that a step further.

---

## Step 1 — Standard Federated Learning (FedAvg)

Understand this first before SplitFed.

In standard Federated Learning:
1. Each **client** (hospital/company) has its own private data and trains a local copy of the full model
2. Instead of sending data, clients send their **model weights** to a central server
3. The server averages all weights (**FedAvg = Federated Averaging**)
4. The averaged global model is sent back to all clients
5. Repeat for multiple rounds

**What's shared**: model weights (not raw data)
**What stays private**: raw data, never leaves the client

### The Problem with Standard FL for Large Models
EfficientNet-B4 has **19 million parameters**. Training a full copy of this model on a simulated IoT device or a hospital edge server that has limited compute is expensive. Transmitting 19M parameters every round is also a lot of communication.

---

## Step 2 — Split Learning

Instead of each client training the full model, the model is **cut into two parts** at a "cut layer":

```
CLIENT SIDE                          SERVER SIDE
-----------                          -----------
Raw ECG →                            
[EfficientNet blocks 0-4]    →   [EfficientNet blocks 5-end]
   (client runs this)         →      (server runs this)
                              →
Activation at cut point -----→    Continue forward pass
(called "smashed data")            Compute loss
                              ←    Send gradient back
Client updates its weights          Server updates its weights
```

**What's shared**: the intermediate activation tensor at the cut point (not raw data, not full weights)
**What stays private**: raw ECG/traffic data, client-side model weights

### Why This Helps
- Client only runs half the model → much less compute on the client device
- Only the cut-layer activation is transmitted → much less data than full model weights

---

## Step 3 — SplitFed = Split Learning + Federated Learning

With multiple clients:
- Each client runs its own client-side model and sends activations to the server
- The server runs a single server-side model, computes loss, sends gradients back
- At the end of each round, the **client-side models are aggregated using FedAvg** (like standard FL)
- The server-side model stays on the server

**Two variants:**

| | SFLv1 | SFLv2 |
|---|---|---|
| Server model | One separate copy per client | Single shared server model |
| Server FedAvg | Yes — server models aggregated | No — one server model for all |
| Communication cost | Higher | Lower |
| Best for | More isolation between clients | Simpler, faster |

---

## What You Applied This To

### For ECG (Healthcare)
- **Client model**: EfficientNet-B4 blocks 0–4 (the feature extraction half)
- **Server model**: EfficientNet-B4 blocks 5–end + neural classification head
- Each client = one simulated hospital with a private subset of 1,000 ECG records
- Data partitioned two ways: **IID** (each client gets balanced classes) and **Non-IID Dirichlet** (clients get skewed distributions — more realistic, since one hospital might see mostly arrhythmia patients and another mostly normal)

### For TON-IoT (Network Security)
- **Client model**: small MLP (33 input features → 64-dimensional activation) with a residual skip connection
- **Server model**: small MLP continuation (64 → 32 → 2 output classes)
- Each client = one simulated company/network site with a different mix of attack types
- Non-IID Dirichlet (alpha=0.3) partition — one client might see mostly scanning, another mostly DDoS

---

## Cut Layer Selection — Why It Matters

Where you cut the model is an important decision with real trade-offs:

| Earlier cut layer | Later cut layer |
|---|---|
| Client does less computation | Client does more computation |
| Smaller activation tensor → less communication | Larger activation tensor → more communication |
| Activation looks more like raw input → **privacy risk** | Activation is more abstract → **more private** |

For healthcare (ECG), lean toward a **later cut** — better privacy is worth the extra communication. You'd profile all candidate cut points (activation size, client compute time) and choose the one that minimizes privacy leakage while keeping client compute under ~200ms.

---

## The Privacy Problem — Smashed Data Leakage

**Important**: sending activations to the server is NOT perfectly private. Research has shown that a malicious (or just curious) server can sometimes **reconstruct the original ECG signal from the activations** using model inversion attacks.

Three defences were designed for this project:

### Defence 1: NoPeek Loss (Recommended)
Add a penalty term during client-side training that **decorrelates** the activations from the raw input. If activations look too much like the raw ECG, the loss increases, pushing the model to produce more abstract representations.

The penalty uses **distance correlation** — a measure of statistical dependence between two sets of data. The goal is to minimize the correlation between raw ECG and the activations without hurting classification accuracy.

### Defence 2: Gaussian Noise on Activations
Before sending activations to the server, add small calibrated Gaussian noise. The server gets a slightly corrupted version — good enough to compute useful gradients, but harder to invert into the original signal. Related to differential privacy.

### Defence 3: 8-Bit Quantization of Activations
Compress activations from 32-bit floats to 8-bit integers before "transmission." This:
- Reduces communication size by 4×
- Makes reconstruction slightly harder (information is lost in quantization)
- Zero accuracy cost if noise level is small

---

## FedAvg vs FedProx — Which Aggregation to Use

**FedAvg** works well when all clients have similar data distributions (IID). When clients have very different data (Non-IID), FedAvg can cause the global model to oscillate — each client pulls weights strongly toward its own skewed distribution.

**FedProx** adds a **proximal penalty** during each client's local training — a regularization term that keeps the local model from drifting too far from the current global model. This is more stable on Non-IID data.

For both the ECG (different patient populations per hospital) and TON-IoT (different attack mixes per network site), FedProx is the better choice.

---

## IID vs Non-IID Partitioning

**IID (Independent and Identically Distributed)**: Every client gets roughly the same class distribution — e.g., each hospital gets 33% Normal, 33% Arrhythmia, 33% Other. Unrealistic but a useful baseline.

**Non-IID Dirichlet(alpha)**: Uses a Dirichlet distribution to give each client a skewed class distribution. Lower alpha = more skewed:
- `alpha=1.0` → roughly IID
- `alpha=0.5` → moderately skewed (one hospital sees 60% arrhythmia, another sees 10%)
- `alpha=0.3` → strongly skewed (realistic for real hospital populations)
- `alpha=0.1` → extreme skew

Running experiments with both IID and Non-IID Dirichlet alpha=0.5 allows you to measure how much the federated approach degrades vs centralized training under realistic conditions.

---

## Current Status — Be Honest About This

The architecture, data partitioning, and training loop are defined. The code files exist (`splitfed_train.py`, `splitfed_toniot_train.py`, configs). The full comparison experiments (centralized vs FL vs SFL IID vs SFL Non-IID) are still being completed.

**How to say this in an interview:**
> *"I've designed the full SplitFed architecture for both datasets and implemented the training loop. I'm still running the experiments to compare centralized vs federated performance across IID and Non-IID conditions. The goal is to quantify the privacy-accuracy trade-off — how much accuracy do you lose when no raw data is shared?"*

---

## Key Concepts You Must Be Able to Define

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
| Cut layer | The layer in the model where it's split between client and server |

---

## One-Paragraph Explanation for the Interview

> *"I'm extending both the ECG and TON-IoT projects with SplitFed — a privacy-preserving training framework that combines Federated Learning and Split Learning. Multiple clients, each holding private data, run the first half of the model locally and send only the intermediate activations — not raw data — to a central server that runs the second half. Client-side models are aggregated using FedAvg between rounds. For the ECG project, the split is at EfficientNet-B4's mid-blocks. For TON-IoT, it's a small MLP with a 64-dimensional bottleneck. I'm also implementing NoPeek loss as a privacy defence against activation inversion attacks. The goal is to quantify how much accuracy you trade away for the privacy guarantee of never sharing raw patient or network data."*

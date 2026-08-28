# ECG Hybrid Classification System | Interview Study Guide

---

## The Problem in Plain English

Doctors use electrocardiograms (ECGs) to check the electrical activity of the heart. A 12-lead ECG records 12 different angles of the heart's electrical signal simultaneously, for about 10 seconds. Cardiologists look at the shape of waves, rhythm regularity, and patterns across all 12 leads to diagnose conditions like atrial fibrillation.

This is time-consuming, requires expertise, and is prone to human fatigue. An automated system that can quickly triage ECGs — normal vs arrhythmia vs other — could help busy clinics flag the urgent cases faster.

This project builds exactly that: an end-to-end pipeline that reads a raw 12-lead ECG recording and classifies it into one of 3 categories, with a confidence score and risk level.

---

## The Dataset

| Property | Value |
|---|---|
| Source | PhysioNet/Computing in Cardiology (CinC) Challenge 2020 |
| Records used | 1,000 ECG recordings |
| Format | `.mat` file (signal) + `.hea` file (metadata) |
| Sampling rate | 500 Hz |
| Leads | 12 (standard clinical ECG leads) |
| Typical duration | ~10 seconds → 5,000 samples per lead per recording |
| Matrix shape | 12 leads × 5,000 samples = 60,000 values per recording |
| Training set | 800 records |
| Test set | 200 records |

---

## The 3 Classes

| Class | Label | What It Means |
|---|---|---|
| Normal | 0 | Normal sinus rhythm — no abnormality detected |
| Arrhythmia | 1 | Irregular rhythm (e.g. atrial fibrillation, flutter) |
| Other | 2 | Other cardiac conditions outside the main two categories |

---

## The Final Results

| Metric | Value |
|---|---|
| Test Accuracy | **92.0%** |
| Macro-F1 | **89.5%** |
| Weighted-F1 | **91.8%** |
| Weighted One-vs-Rest AUC | **97.1%** |
| Arrhythmia Recall | **95.6%** |

---

## How the Pipeline Works — Step by Step

### Step 1: Load the Raw ECG

Each recording is a pair of files:
- `.mat`: a 12×5000 matrix of voltage values (one row per lead)
- `.hea`: a header with metadata — patient age, sex, sampling frequency, lead names, and diagnostic labels (SNOMED-CT codes like "164889003" = Atrial Fibrillation)

### Step 2: Signal Preprocessing

- **Bandpass filter** (0.5–40 Hz): removes low-frequency baseline wander and high-frequency muscle noise
- **Amplitude normalization**: each lead is scaled to a consistent range so the model doesn't get confused by recording equipment differences

### Step 3: Feature Extraction — Two Strategies Tested

#### Strategy A: Handcrafted Features (tried, not final)
These are features that cardiologists actually care about:
- **Heart rate** (beats per minute, from RR interval)
- **RR interval statistics**: mean, std, min, max (RR = time between consecutive R-peaks)
- **HRV (Heart Rate Variability)**: RMSSD, pNN50 — measures of how irregular the rhythm is
- **P wave, QRS complex, T wave statistics**: duration and amplitude from the waveform shape
- **Signal energy and amplitude** per lead

These give a clinically interpretable feature vector, but they depend on accurate peak detection — which can fail on noisy or irregular signals.

#### Strategy B: Deep Features from CWT + EfficientNet-B4 (FINAL CHOICE)

**Why not just feed the raw ECG into a neural network?**
The raw signal is 12 × 5,000 = 60,000 values. 1D CNNs on raw signals need a lot of data and careful architecture design. Instead, we convert the signal to a 2D image first.

**What is a CWT Scalogram?**
A Continuous Wavelet Transform (CWT) takes a 1D time-series signal and converts it into a 2D image. The x-axis is time, the y-axis is frequency, and the colour/intensity at each point shows how strongly that frequency is present at that moment.

For an ECG: the QRS complex (the sharp peak) shows up as a burst of high-frequency energy. The T wave (slower, rounded) shows as lower-frequency energy. Irregular rhythms in atrial fibrillation show as chaotic patterns across time.

We select 3 leads (leads I, II, and V5 — standard clinical leads with strong diagnostic signal), compute the CWT scalogram for each, stack them into a 3-channel image (like RGB), and resize to 224×224 pixels.

**Why EfficientNet-B4?**
EfficientNet-B4 is a deep convolutional neural network pre-trained on ImageNet (1.2 million images, 1,000 classes). Its job here is not to classify — we remove its final classification head. Instead, we pass the scalogram image through EfficientNet-B4 and extract the 1,792-dimensional feature vector from the penultimate layer.

This 1,792-vector is a rich, abstract representation of the patterns in the ECG scalogram. EfficientNet-B4's pre-training means it already knows how to detect complex shapes, textures, and patterns in 2D images — we transfer that capability to ECG scalograms.

**Why LightGBM on top, not the EfficientNet classification head?**
Fine-tuning a full 19M-parameter EfficientNet on 800 records would overfit badly. Instead, we freeze EfficientNet entirely (no weight updates) and train only a LightGBM classifier on the 1,792-dimensional embeddings. LightGBM:
- Trains in seconds (not hours)
- Handles class imbalance with `is_unbalance=True`
- Doesn't overfit on small datasets like 800 records
- Is easy to tune with few hyperparameters

### Step 4: Classification

LightGBM receives the 1,792-dim EfficientNet embedding and outputs:
- Class prediction (Normal / Arrhythmia / Other)
- Class probability scores (used for confidence %)

### Step 5: Risk Assessment Layer

On top of the base prediction, a risk layer adds:
- **Confidence percentage** (from the max class probability)
- **Risk level**: High (arrhythmia confidence > 70%), Medium (40–70%), Low (<40% or normal)
- **HRV metrics** (RMSSD, pNN50) reported alongside the ML prediction
- **Natural-language explanation** of what drove the classification

### Step 6: Dashboard

A Next.js frontend deployed on Vercel shows:
- Patient list with predictions and risk levels
- Individual record view with ECG waveform visualization
- Confidence breakdown per class
- HRV analysis

---

## The 3 Experiments Run

| Strategy | Description | Why It Lost |
|---|---|---|
| Handcrafted only | HRV + waveform features → LightGBM | Lower performance; depends on clean peak detection |
| Hybrid | Handcrafted + EfficientNet-B4 embeddings concatenated → LightGBM | Did not consistently outperform B4-only on 800 records |
| **EfficientNet-B4 only** | 1,792-dim embeddings → LightGBM | **Best held-out test performance — final model** |

---

## Why Arrhythmia Recall (95.6%) Is the Most Important Metric

In clinical screening, the cost of a **false negative** (missing an arrhythmia) is much higher than a **false positive** (flagging a normal ECG for review). A missed arrhythmia could mean an untreated condition that leads to stroke or cardiac arrest. An extra review just means a cardiologist checks one more ECG. So the system was optimized to have very high recall on arrhythmia even if it means occasionally flagging some normal cases.

---

## Key Technical Questions + Honest Answers

**Q: What is a CWT scalogram and why use it?**
> A CWT converts a 1D signal into a 2D time-frequency image. It captures how different frequencies evolve over time — the QRS complex looks like a sharp high-frequency burst; normal rhythm looks regular, AF looks chaotic. Converting to an image lets us use powerful pre-trained vision models like EfficientNet-B4 that already know how to extract complex 2D patterns.

**Q: Why EfficientNet-B4 specifically?**
> It's one of the strongest image encoders for its size. The -B4 variant (19M parameters) gives 1,792-dimensional embeddings — rich enough to capture subtle ECG patterns. Larger B7 would give even richer features but is slower. B4 is a good balance for a prototype.

**Q: Why not fine-tune EfficientNet on the ECG data?**
> 800 training records is very small for fine-tuning a 19M-parameter network. You'd get severe overfitting. Using it as a frozen feature extractor and training only LightGBM avoids this.

**Q: Is this a real medical device?**
> No. It's a clinical decision-support prototype and an academic ML project. It would need clinical trials, regulatory approval (FDA/CE marking), and extensive validation on diverse patient populations before use in any clinical setting. The dashboard is for demonstration only.

**Q: What are the limitations?**
- Only 1,000 records — small for medical AI; models trained on this may not generalize well
- Simplified to 3 classes; real clinical ECG classification has 24+ distinct conditions
- No validation on independent clinical populations — tested on a held-out portion of the same dataset
- EfficientNet features are not directly interpretable by cardiologists ("why does dimension 847 matter?")
- Not tested on pediatric patients, patients with pacemakers, or other edge cases

---

## The SplitFed Extension (Mention If Asked)

There's an ongoing extension applying **Federated Learning + Split Learning** (SplitFed) to this project. The idea: multiple hospitals each have their own private ECG records. Standard FL would train a shared model without sharing raw data. SplitFed additionally splits the model itself — the hospital runs the first part of EfficientNet-B4, sends only intermediate activations to a central server (not raw ECG signals), and the server runs the second part. This is even more private than standard FL. See `SplitFed_Interview_Report.md` for details.

---

## One-Paragraph Explanation for the Interview

> *"I built an ECG classification system using a hybrid approach: I convert 12-lead ECG signals into Continuous Wavelet Transform scalogram images — 2D time-frequency representations — and feed them through a frozen EfficientNet-B4 model to extract 1,792-dimensional feature embeddings. A LightGBM classifier trained on those embeddings classifies each recording as Normal, Arrhythmia, or Other. On a 200-record test set from the PhysioNet/CinC 2020 challenge, it achieved 92% accuracy, 97.1% weighted AUC, and most importantly, 95.6% arrhythmia recall — the key clinical safety metric. I also built a Next.js dashboard deployed on Vercel to visualize predictions interactively."*

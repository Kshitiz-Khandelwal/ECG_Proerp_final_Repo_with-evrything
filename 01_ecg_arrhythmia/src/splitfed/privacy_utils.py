"""
privacy_utils.py
----------------
Privacy measurement utilities for SplitFed.

Implements three complementary privacy metrics for smashed data (activations
transmitted between clients and server):

  1. distance_correlation()    — NoPeek loss term (Vepakomma et al. 2020)
     Measures statistical dependence between raw input and smashed activation.
     Used as a regularisation penalty during client training to push activations
     away from raw data. Lower = more private.

  2. measure_activation_leakage()  — Mutual Information Score (MIS)
     Estimates mutual information between raw ECG features and smashed data.
     Uses sklearn's non-parametric MI estimator. Lower = more private.

  3. report_privacy_metrics()  — Aggregate reporter
     Computes and returns all available metrics for a given batch.
     Optionally runs a reconstruction quality estimate if an inversion network
     is provided (PSNR of inverted signal).

References
----------
  Vepakomma et al., 2020 — "NoPeek: Information Leakage Reduction to Share
    Activations in Distributed Deep Learning" (ICDMW 2020)
  Pasquini et al., 2021 — "Unleashing the Tiger: Inference Attacks on Split
    Learning" (CCS 2021)
  Scientific Reports, Dec 2025 — "Splitting smarter: DP for healthcare SplitFed"
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# 1. Distance Correlation (NoPeek Loss)
# ──────────────────────────────────────────────────────────────────────────────

def distance_correlation(X: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """
    Compute the distance correlation between input X and smashed activation Z.

    Distance correlation is zero if and only if X and Z are statistically
    independent (for continuous distributions). This makes it a stronger
    independence measure than Pearson correlation, which only captures linear
    dependence.

    Used as the NoPeek privacy regularisation term:
        loss_total = loss_task + alpha * distance_correlation(X, Z)

    Parameters
    ----------
    X : torch.Tensor, shape (B, ...)
        Raw input batch (e.g. scalogram images, shape B×3×H×W).
        Will be flattened to (B, D_x).
    Z : torch.Tensor, shape (B, ...)
        Smashed activation batch at the split point.
        Will be flattened to (B, D_z).

    Returns
    -------
    dcor : torch.Tensor  (scalar)
        Distance correlation in [0, 1]. Lower → more independent → more private.

    Notes
    -----
    Based on the NoPeek paper implementation. Numerically stabilised with
    eps=1e-8 to avoid division by zero.
    """
    X = X.reshape(X.size(0), -1).float()
    Z = Z.reshape(Z.size(0), -1).float()

    # Pairwise L2 distance matrices: (B, B)
    a = torch.cdist(X, X, p=2)
    b = torch.cdist(Z, Z, p=2)

    # Double-centre the distance matrices
    a_row  = a.mean(dim=1, keepdim=True)   # row means
    a_col  = a.mean(dim=0, keepdim=True)   # col means
    a_mean = a.mean()                       # grand mean
    b_row  = b.mean(dim=1, keepdim=True)
    b_col  = b.mean(dim=0, keepdim=True)
    b_mean = b.mean()

    A = a - a_row - a_col + a_mean         # double-centred A
    B = b - b_row - b_col + b_mean         # double-centred B

    # Distance covariance and variances
    dcov2  = (A * B).mean()
    dvar_X = (A * A).mean().clamp(min=0.0)
    dvar_Z = (B * B).mean().clamp(min=0.0)

    # Distance correlation (normalised)
    dcor = dcov2 / (dvar_X * dvar_Z + 1e-8).sqrt()
    return dcor


# ──────────────────────────────────────────────────────────────────────────────
# 2. Mutual Information Score (MIS)
# ──────────────────────────────────────────────────────────────────────────────

def measure_activation_leakage(
    raw_flat: np.ndarray,
    smashed_flat: np.ndarray,
    n_neighbors: int = 3,
) -> np.ndarray:
    """
    Estimate mutual information between raw input features and smashed activations.

    Uses sklearn's non-parametric mutual_info_regression estimator (k-NN based,
    no distributional assumptions).

    Parameters
    ----------
    raw_flat : np.ndarray, shape (N, D_raw)
        Flattened raw input — each row is one sample, each column one feature.
    smashed_flat : np.ndarray, shape (N, D_smash)
        Flattened smashed activation — same number of rows as raw_flat.
    n_neighbors : int
        Number of neighbours for the MI estimator (higher = more stable,
        slower).

    Returns
    -------
    mi_per_smash_dim : np.ndarray, shape (D_smash,)
        Estimated MI between the first raw feature (raw_flat[:, 0]) and each
        smashed dimension. Average over this array for a single scalar metric.

    Notes
    -----
    Computing MI for ALL raw×smashed dimension pairs would be O(D_raw × D_smash)
    and infeasible for high-dimensional activations. We use raw_flat[:, 0] as a
    representative proxy (the first principal raw-input dimension).
    """
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        raise ImportError(
            "scikit-learn is required for measure_activation_leakage. "
            "Install with: pip install scikit-learn"
        )

    # Take first raw feature column as the target signal
    y = raw_flat[:, 0].astype(np.float64)
    X = smashed_flat.astype(np.float64)

    # Clip to prevent degenerate cases
    if not np.isfinite(y).all():
        y = np.nan_to_num(y)
    if not np.isfinite(X).all():
        X = np.nan_to_num(X)

    mi = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=42)
    return mi


# ──────────────────────────────────────────────────────────────────────────────
# 3. Gaussian Noise Defence
# ──────────────────────────────────────────────────────────────────────────────

def add_gaussian_noise(
    fx: torch.Tensor,
    sigma: float,
    training: bool = True,
) -> torch.Tensor:
    """
    Add calibrated Gaussian noise to smashed activations before server transmission.

    Defence 2 from the improved plan: degrades activation quality enough to
    resist inversion attacks while preserving task utility.

    Parameters
    ----------
    fx : torch.Tensor
        Smashed activation tensor (already detached).
    sigma : float
        Noise standard deviation. Sweep 0.001–0.05. Larger = more private,
        lower accuracy.
    training : bool
        If False (eval mode), no noise is added (noise only during training).

    Returns
    -------
    fx_noisy : torch.Tensor
        Noise-corrupted activation (same shape as fx).
    """
    if not training or sigma <= 0.0:
        return fx
    return fx + torch.randn_like(fx) * sigma


# ──────────────────────────────────────────────────────────────────────────────
# 4. 8-bit Activation Quantization
# ──────────────────────────────────────────────────────────────────────────────

def quantize_activation(
    fx: torch.Tensor,
    bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uniform min-max quantization of smashed activations.

    Reduces activation transfer size by 4× (float32 → uint8).
    In a real distributed system, only the uint8 tensor, scale, and min_val
    would be transmitted. In simulation we track the theoretical byte count.

    Parameters
    ----------
    fx : torch.Tensor
        Float32 activation tensor.
    bits : int
        Number of quantization bits (default 8 → 256 levels).

    Returns
    -------
    fx_q    : torch.Tensor (dtype=torch.uint8)  — quantised tensor
    scale   : torch.Tensor (scalar)             — quantisation step size
    min_val : torch.Tensor (scalar)             — minimum activation value
    """
    min_val = fx.min()
    max_val = fx.max()
    scale = (max_val - min_val) / float(2 ** bits - 1)
    # Clamp to [0, 255] and cast to uint8
    fx_q = ((fx - min_val) / (scale + 1e-8)).round().clamp(0, 2 ** bits - 1).to(torch.uint8)
    return fx_q, scale.detach(), min_val.detach()


def dequantize_activation(
    fx_q: torch.Tensor,
    scale: torch.Tensor,
    min_val: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstruct float32 activation from uint8 quantised tensor.

    Call this on the server side after receiving the quantised activation.
    The dequantised tensor will have requires_grad=False; call
    .requires_grad_(True) before passing to the server model.

    Parameters
    ----------
    fx_q    : torch.Tensor (uint8)
    scale   : torch.Tensor (scalar float)
    min_val : torch.Tensor (scalar float)

    Returns
    -------
    fx_dequant : torch.Tensor (float32)
    """
    return fx_q.float() * scale + min_val


def simulated_transfer_bytes(fx_q: torch.Tensor, quantized: bool = True) -> int:
    """Return the number of bytes this activation would occupy over the wire."""
    if quantized:
        return fx_q.numel() * 1   # uint8 = 1 byte/element
    return fx_q.numel() * 4       # float32 = 4 bytes/element


# ──────────────────────────────────────────────────────────────────────────────
# 5. Aggregate Privacy Reporter
# ──────────────────────────────────────────────────────────────────────────────

def report_privacy_metrics(
    raw_batch: torch.Tensor,
    smashed_batch: torch.Tensor,
    inversion_net: nn.Module | None = None,
    compute_mis: bool = False,
    n_mis_samples: int = 256,
) -> dict:
    """
    Compute all available privacy metrics for a single batch.

    Parameters
    ----------
    raw_batch : torch.Tensor, shape (B, ...)
        Raw input (e.g. scalogram images or raw ECG vectors).
    smashed_batch : torch.Tensor, shape (B, ...)
        Smashed activation tensor at split point (detached).
    inversion_net : nn.Module | None
        Optional: a trained inversion network. If provided, PSNR is computed.
    compute_mis : bool
        If True, run the (slow) MI estimator. Disable for per-batch reporting;
        enable for periodic (e.g. every 5 rounds) reporting.
    n_mis_samples : int
        Number of samples to use for MI estimation (subsampled if batch < this).

    Returns
    -------
    metrics : dict
        Keys:
          'distance_correlation' : float  (lower = more private)
          'mutual_info_score'    : float | None
          'psnr_db'              : float | None  (higher = less private)
    """
    metrics: dict = {}

    # 1. Distance correlation (fast, differentiable)
    with torch.no_grad():
        dc = distance_correlation(raw_batch.detach(), smashed_batch.detach())
    metrics["distance_correlation"] = float(dc.item())

    # 2. Mutual Information Score (slow, non-parametric)
    if compute_mis:
        n = min(len(raw_batch), n_mis_samples)
        raw_np = raw_batch[:n].detach().cpu().numpy().reshape(n, -1)
        smash_np = smashed_batch[:n].detach().cpu().numpy().reshape(n, -1)
        try:
            mi = measure_activation_leakage(raw_np, smash_np)
            metrics["mutual_info_score"] = float(mi.mean())
        except Exception as exc:
            metrics["mutual_info_score"] = None
            metrics["mutual_info_score_error"] = str(exc)
    else:
        metrics["mutual_info_score"] = None

    # 3. PSNR via inversion network
    if inversion_net is not None:
        inversion_net.eval()
        with torch.no_grad():
            recon = inversion_net(smashed_batch.detach())
            mse = F.mse_loss(recon, raw_batch.detach())
            psnr = 10.0 * torch.log10(1.0 / (mse + 1e-10))
        metrics["psnr_db"] = float(psnr.item())
    else:
        metrics["psnr_db"] = None

    return metrics

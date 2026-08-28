"""
privacy_utils.py
----------------
Privacy measurement utilities for TON-IoT SplitFed.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def distance_correlation(X: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """
    Compute the distance correlation between input X and smashed activation Z.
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


def measure_activation_leakage(
    raw_flat: np.ndarray,
    smashed_flat: np.ndarray,
    n_neighbors: int = 3,
) -> np.ndarray:
    """
    Estimate mutual information between raw input features and smashed activations.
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


def add_gaussian_noise(
    fx: torch.Tensor,
    sigma: float,
    training: bool = True,
) -> torch.Tensor:
    """
    Add calibrated Gaussian noise to smashed activations before server transmission.
    """
    if not training or sigma <= 0.0:
        return fx
    return fx + torch.randn_like(fx) * sigma


def quantize_activation(
    fx: torch.Tensor,
    bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uniform min-max quantization of smashed activations.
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
    """
    return fx_q.float() * scale + min_val


def simulated_transfer_bytes(fx_q: torch.Tensor, quantized: bool = True) -> int:
    """Return the number of bytes this activation would occupy over the wire."""
    if quantized:
        return fx_q.numel() * 1   # uint8 = 1 byte/element
    return fx_q.numel() * 4       # float32 = 4 bytes/element


def report_privacy_metrics(
    raw_batch: torch.Tensor,
    smashed_batch: torch.Tensor,
    inversion_net: nn.Module | None = None,
    compute_mis: bool = False,
    n_mis_samples: int = 256,
) -> dict:
    """
    Compute all available privacy metrics for a single batch.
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

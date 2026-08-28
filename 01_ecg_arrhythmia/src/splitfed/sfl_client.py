"""
sfl_client.py
-------------
Client-side class for SplitFed ECG training (Improved Plan version).

Upgrades over the original:
  - NoPeek distance correlation loss (Vepakomma et al. 2020)
  - FedProx proximal regularisation term (Li et al. 2020)
  - 8-bit activation quantization before server transmission
  - Gaussian noise defence on smashed activations
  - Privacy metrics collected per round

Each simulated client:
  1. Owns a LOCAL SHARD of ECG records (raw .mat files stay on the client).
  2. Runs preprocessing → CWT scalogram → client-side EfficientNet blocks.
  3. Optionally quantizes the activation to uint8 (4× communication saving).
  4. Optionally adds Gaussian noise to the activation for privacy.
  5. Detaches and sends (activation, handcrafted_features, labels) to server.
  6. Applies NoPeek DC loss penalty on the client side.
  7. Applies FedProx proximal penalty to keep weights near global model.
  8. Receives gradient back from server, backpropagates, updates weights.

Privacy property:
  Raw ECG signals NEVER leave the client scope.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_SRC = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROJECT_SRC.parent

if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from ecg_io import ECGRecord, load_ecg_mat
from handcrafted_features_v2 import HANDCRAFTED_FEATURES, extract_enhanced_handcrafted_features
from scalogram import build_3channel_scalogram

from splitfed.fed_avg import fed_prox_penalty
from splitfed.privacy_utils import (
    add_gaussian_noise,
    distance_correlation,
    dequantize_activation,
    quantize_activation,
    report_privacy_metrics,
)
from splitfed.sfl_server import evaluate_server, train_server


# ──────────────────────────────────────────────────────────────────────────────
# Dataset wrapper (unchanged from original)
# ──────────────────────────────────────────────────────────────────────────────
class ECGShardDataset(Dataset):
    """
    A PyTorch Dataset representing a single client's local ECG data shard.

    Each item returns:
        scalogram_tensor : torch.Tensor  (3, H, W) — float32 in [0,1]
        handcrafted_tensor : torch.Tensor  (17,) — float32
        label : torch.Tensor  (scalar long)
    """

    def __init__(
        self,
        records: list[ECGRecord],
        indices: list[int],
        target_size: tuple[int, int],
        transform=None,
        lead_indices: tuple[int, int, int] = (0, 1, 10),
    ):
        self.records = records
        self.indices = indices
        self.target_size = target_size
        self.transform = transform
        self.lead_indices = lead_indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[self.indices[item]]

        try:
            ecg = load_ecg_mat(record.mat_path)
        except Exception:
            dummy_img = torch.zeros(3, *self.target_size)
            dummy_hc = torch.zeros(len(HANDCRAFTED_FEATURES))
            return dummy_img, dummy_hc, torch.tensor(record.label, dtype=torch.long)

        scalogram_np = build_3channel_scalogram(
            ecg,
            fs=record.sampling_frequency,
            lead_indices=self.lead_indices,
            target_size=self.target_size,
        )

        pil_img = Image.fromarray(scalogram_np).convert("RGB")
        if self.transform is not None:
            img_tensor = self.transform(pil_img)
        else:
            img_tensor = torch.from_numpy(
                np.array(pil_img, dtype=np.float32) / 255.0
            ).permute(2, 0, 1)

        try:
            feat_dict = extract_enhanced_handcrafted_features(
                ecg[self.lead_indices[1]], fs=record.sampling_frequency
            )
            hc_values = [float(feat_dict.get(f, 0.0)) for f in HANDCRAFTED_FEATURES]
        except Exception:
            hc_values = [0.0] * len(HANDCRAFTED_FEATURES)

        hc_tensor = torch.tensor(hc_values, dtype=torch.float32)
        label = torch.tensor(record.label, dtype=torch.long)

        return img_tensor, hc_tensor, label


# ──────────────────────────────────────────────────────────────────────────────
# SFL Client (Improved)
# ──────────────────────────────────────────────────────────────────────────────
class ECGSFLClient:
    """
    Simulated federated client for ECG SplitFed training (Improved version).

    Parameters
    ----------
    client_id : int
    records : list[ECGRecord]
    train_indices : list[int]
    test_indices : list[int]
    target_size : tuple[int, int]
    device : str
    transform : torchvision transform
    batch_size : int
    local_ep : int
    lr : float
    alpha_nopeek : float
        Weight for the NoPeek distance correlation privacy penalty.
        0.0 → disabled. ~0.1–0.5 recommended. (splitfed_config.ALPHA_NOPEEK)
    sigma_noise : float
        Std dev of Gaussian noise added to smashed activations before server.
        0.0 → disabled. (splitfed_config.SIGMA_NOISE)
    mu_fedprox : float
        FedProx proximal penalty coefficient.
        0.0 → pure FedAvg. 0.01 → FedProx default. (splitfed_config.MU_FEDPROX)
    use_quantization : bool
        If True, activations are quantized to uint8 before server transmission.
        Communication cost is tracked in bytes. (splitfed_config.USE_QUANTIZATION)
    lead_indices : tuple[int, int, int]
    """

    def __init__(
        self,
        client_id: int,
        records: list[ECGRecord],
        train_indices: list[int],
        test_indices: list[int],
        target_size: tuple[int, int],
        device: str,
        transform,
        batch_size: int = 16,
        local_ep: int = 1,
        lr: float = 1e-4,
        alpha_nopeek: float = 0.0,
        sigma_noise: float = 0.0,
        mu_fedprox: float = 0.0,
        use_quantization: bool = False,
        lead_indices: tuple[int, int, int] = (0, 1, 10),
    ):
        self.client_id = client_id
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.alpha_nopeek = alpha_nopeek
        self.sigma_noise = sigma_noise
        self.mu_fedprox = mu_fedprox
        self.use_quantization = use_quantization

        train_ds = ECGShardDataset(records, train_indices, target_size, transform, lead_indices)
        test_ds  = ECGShardDataset(records, test_indices,  target_size, transform, lead_indices)

        self.train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
        )
        self.test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False
        )

        # Bytes communicated this training run (updated per batch)
        self.total_bytes_sent: int = 0

    def train(
        self,
        net: nn.Module,
        net_glob_frozen: nn.Module,
        criterion: nn.Module,
        lr: float,
        log_fn=None,
    ) -> tuple[dict, dict]:
        """
        Run `self.local_ep` epochs of SplitFed training.

        Includes:
          1. NoPeek DC loss (if alpha_nopeek > 0)
          2. Gaussian noise on smashed data (if sigma_noise > 0)
          3. 8-bit quantization (if use_quantization)
          4. FedProx proximal penalty (if mu_fedprox > 0)

        Parameters
        ----------
        net : nn.Module
            Client-side model (copy of global, will be updated locally).
        net_glob_frozen : nn.Module
            Frozen snapshot of global model at round start (for FedProx).
            Pass copy.deepcopy(net_glob_client) before training.
        criterion : nn.Module
            Loss function (not used directly here; passed to train_server).
        lr : float
        log_fn : callable | None

        Returns
        -------
        state_dict : dict
            Updated client model weights.
        round_stats : dict
            Communication cost and privacy metrics for this round.
        """
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)

        round_bytes_sent = 0
        privacy_metrics_list: list[dict] = []

        for local_epoch in range(self.local_ep):
            len_batch = len(self.train_loader)

            for batch_idx, (images, handcrafted, labels) in enumerate(self.train_loader):
                images     = images.to(self.device)
                handcrafted = handcrafted.to(self.device)
                labels     = labels.to(self.device)

                optimizer.zero_grad()

                # ── CLIENT forward pass ──────────────────────────────────────
                fx = net(images)                   # activation at split point

                # ── Quantization (8-bit, 4× communication saving) ────────────
                if self.use_quantization:
                    fx_q, scale, min_val = quantize_activation(fx.detach(), bits=8)
                    round_bytes_sent += fx_q.numel() * 1   # uint8 = 1 byte
                    client_fx = dequantize_activation(fx_q, scale, min_val).to(self.device)
                    client_fx = client_fx.detach().requires_grad_(True)
                else:
                    round_bytes_sent += fx.numel() * 4     # float32 = 4 bytes
                    client_fx = fx.clone().detach().requires_grad_(True)

                # ── Gaussian noise defence ────────────────────────────────────
                if self.sigma_noise > 0.0:
                    client_fx_send = add_gaussian_noise(client_fx, self.sigma_noise, training=True)
                else:
                    client_fx_send = client_fx

                # ── Collect privacy metrics (every 10 batches, not every batch) ─
                if batch_idx % 10 == 0:
                    pm = report_privacy_metrics(
                        raw_batch=images,
                        smashed_batch=client_fx_send,
                        compute_mis=False,   # MIS is slow; enable in Phase 3 reporting
                    )
                    privacy_metrics_list.append(pm)

                # ── Call server ───────────────────────────────────────────────
                dfx = train_server(
                    fx_client=client_fx_send,
                    handcrafted=handcrafted,
                    y=labels,
                    l_epoch_count=local_epoch,
                    l_epoch=self.local_ep,
                    idx=self.client_id,
                    len_batch=len_batch,
                    device=self.device,
                    criterion=criterion,
                    lr=lr,
                    log_fn=log_fn,
                )

                # ── CLIENT backward: task gradient ────────────────────────────
                # Map the gradient back through quantization/noise chain
                if self.use_quantization:
                    # Gradient flows through dequant (linear, scale factor)
                    fx.backward(dfx)
                else:
                    fx.backward(dfx)

                # ── NoPeek privacy penalty ────────────────────────────────────
                if self.alpha_nopeek > 0.0:
                    dc_loss = distance_correlation(images.detach(), fx.detach())
                    privacy_penalty = self.alpha_nopeek * dc_loss
                    # Need a fresh forward to get a differentiable activation
                    # (fx is already backward'd above — recompute for penalty)
                    net.train()
                    fx2 = net(images)
                    dc_loss2 = distance_correlation(images, fx2)
                    (self.alpha_nopeek * dc_loss2).backward()

                # ── FedProx proximal penalty ──────────────────────────────────
                if self.mu_fedprox > 0.0:
                    prox = fed_prox_penalty(net, net_glob_frozen, self.mu_fedprox)
                    prox.backward()

                optimizer.step()

        self.total_bytes_sent += round_bytes_sent

        # Aggregate privacy metrics for this round
        round_stats = {
            "bytes_sent_this_round": round_bytes_sent,
            "total_bytes_sent": self.total_bytes_sent,
        }
        if privacy_metrics_list:
            round_stats["avg_distance_correlation"] = float(
                sum(m["distance_correlation"] for m in privacy_metrics_list) / len(privacy_metrics_list)
            )
        else:
            round_stats["avg_distance_correlation"] = None

        return net.state_dict(), round_stats

    def evaluate(
        self,
        net: nn.Module,
        ell: int,
        criterion: nn.Module,
        log_fn=None,
    ) -> None:
        """Run one pass through the test set. Calls evaluate_server() per batch."""
        net.eval()
        len_batch = len(self.test_loader)

        with torch.no_grad():
            for images, handcrafted, labels in self.test_loader:
                images      = images.to(self.device)
                handcrafted = handcrafted.to(self.device)
                labels      = labels.to(self.device)

                fx = net(images)

                evaluate_server(
                    fx_client=fx,
                    handcrafted=handcrafted,
                    y=labels,
                    idx=self.client_id,
                    len_batch=len_batch,
                    ell=ell,
                    device=self.device,
                    criterion=criterion,
                    log_fn=log_fn,
                )

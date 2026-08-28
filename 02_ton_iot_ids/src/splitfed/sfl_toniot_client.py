"""
sfl_toniot_client.py
--------------------
Client-side class for SplitFed TON-IoT training.
Supports NoPeek correlation penalty, FedProx proximal regularization, activation quantization,
Gaussian noise defense, and communication tracking.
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

from splitfed.fed_avg import fed_prox_penalty
from splitfed.privacy_utils import (
    add_gaussian_noise,
    distance_correlation,
    dequantize_activation,
    quantize_activation,
    report_privacy_metrics,
)
from splitfed.sfl_server import evaluate_server, train_server


class TONIoTShardDataset(Dataset):
    """
    A PyTorch Dataset representing a single client's local TON-IoT tabular feature shard.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, indices: list[int]):
        self.X = torch.tensor(X[indices], dtype=torch.float32)
        self.y = torch.tensor(y[indices], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class TONIoT_SFLClient:
    """
    Simulated federated client for TON-IoT SplitFed training.
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_indices: list[int],
        X_test: np.ndarray,
        y_test: np.ndarray,
        test_indices: list[int],
        batch_size: int = 64,
        local_ep: int = 1,
        lr: float = 1e-3,
        alpha_nopeek: float = 0.0,
        sigma_noise: float = 0.0,
        mu_fedprox: float = 0.0,
        use_quantization: bool = False,
        device: str = "cpu",
    ):
        self.client_id = client_id
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.alpha_nopeek = alpha_nopeek
        self.sigma_noise = sigma_noise
        self.mu_fedprox = mu_fedprox
        self.use_quantization = use_quantization

        train_ds = TONIoTShardDataset(X_train, y_train, train_indices)
        test_ds  = TONIoTShardDataset(X_test, y_test, test_indices)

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
        Run local epochs of SplitFed training.
        """
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)

        round_bytes_sent = 0
        privacy_metrics_list: list[dict] = []

        for local_epoch in range(self.local_ep):
            len_batch = len(self.train_loader)

            for batch_idx, (features, labels) in enumerate(self.train_loader):
                features = features.to(self.device)
                labels   = labels.to(self.device)

                optimizer.zero_grad()

                # CLIENT forward pass
                fx = net(features)  # activation at split point

                # Quantization (8-bit, 4x communication saving)
                if self.use_quantization:
                    fx_q, scale, min_val = quantize_activation(fx.detach(), bits=8)
                    round_bytes_sent += fx_q.numel() * 1   # uint8 = 1 byte
                    client_fx = dequantize_activation(fx_q, scale, min_val).to(self.device)
                    client_fx = client_fx.detach().requires_grad_(True)
                else:
                    round_bytes_sent += fx.numel() * 4     # float32 = 4 bytes
                    client_fx = fx.clone().detach().requires_grad_(True)

                # Gaussian noise defence
                if self.sigma_noise > 0.0:
                    client_fx_send = add_gaussian_noise(client_fx, self.sigma_noise, training=True)
                else:
                    client_fx_send = client_fx

                # Collect privacy metrics (every 10 batches)
                if batch_idx % 10 == 0:
                    pm = report_privacy_metrics(
                        raw_batch=features,
                        smashed_batch=client_fx_send,
                        compute_mis=False,
                    )
                    privacy_metrics_list.append(pm)

                # Call server
                dfx = train_server(
                    fx_client=client_fx_send,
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

                # CLIENT backward: task gradient
                if self.use_quantization:
                    fx.backward(dfx)
                else:
                    fx.backward(dfx)

                # NoPeek privacy penalty
                if self.alpha_nopeek > 0.0:
                    dc_loss = distance_correlation(features.detach(), fx.detach())
                    # Fresh forward to get a differentiable activation
                    net.train()
                    fx2 = net(features)
                    dc_loss2 = distance_correlation(features, fx2)
                    (self.alpha_nopeek * dc_loss2).backward()

                # FedProx proximal penalty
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
        """Run evaluation pass."""
        net.eval()
        len_batch = len(self.test_loader)

        with torch.no_grad():
            for features, labels in self.test_loader:
                features = features.to(self.device)
                labels   = labels.to(self.device)

                fx = net(features)

                evaluate_server(
                    fx_client=fx,
                    y=labels,
                    idx=self.client_id,
                    len_batch=len_batch,
                    ell=ell,
                    device=self.device,
                    criterion=criterion,
                    log_fn=log_fn,
                )

"""
toniot_server_model.py
----------------------
SERVER-SIDE MLP model for TON-IoT SplitFed.

Receives the 64-dimensional split-point activation from the client,
completes the forward pass, computes loss, backpropagates, and returns
the gradient at the split point back to the client.

Supports two classification tasks:
  Binary  : num_classes=2  (benign=0, attack=1)
  Multi   : num_classes=10 (attack type: Normal/Scanning/DoS/DDoS/...)

The server NEVER sees raw network packet features — only the 64-dim
abstract activation from the client's MLP.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from splitfed.toniot_client_model import SPLIT_DIM


# TON-IoT class counts
N_CLASSES_BINARY: int = 2
N_CLASSES_MULTI: int = 10   # 9 attack types + 1 benign (exact count from dataset)


class TONIoT_ServerModel(nn.Module):
    """
    Server-side MLP for TON-IoT SplitFed classification.

    Parameters
    ----------
    split_dim : int
        Dimension of the incoming activation from the client (default 64).
    num_classes : int
        2 for binary classification, up to 10 for multi-class attack type.

    Architecture
    ------------
    Linear(64 → 32) → BatchNorm1d → ReLU
    Linear(32 → num_classes)   [logits, no softmax]
    """

    def __init__(
        self,
        split_dim: int = SPLIT_DIM,
        num_classes: int = N_CLASSES_BINARY,
    ):
        super().__init__()
        self.split_dim = split_dim
        self.num_classes = num_classes

        self.fc3 = nn.Linear(split_dim, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, split_dim)
            Activation tensor received from the client.
            Must have requires_grad=True so gradients flow back.

        Returns
        -------
        logits : torch.Tensor, shape (B, num_classes)
        """
        h = F.relu(self.bn3(self.fc3(x)))
        return self.out(h)


def build_toniot_server_model(
    split_dim: int = SPLIT_DIM,
    num_classes: int = N_CLASSES_BINARY,
    device: str | None = None,
) -> tuple[TONIoT_ServerModel, str]:
    """
    Convenience factory for the TON-IoT server model.

    Returns
    -------
    model : TONIoT_ServerModel
    device : str
    """
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TONIoT_ServerModel(split_dim=split_dim, num_classes=num_classes).to(resolved)
    return model, resolved

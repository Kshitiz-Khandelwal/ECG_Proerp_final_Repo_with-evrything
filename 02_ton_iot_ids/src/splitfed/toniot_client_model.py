"""
toniot_client_model.py
----------------------
CLIENT-SIDE MLP model for TON-IoT SplitFed.

Adapted from the improved plan §2.1 architecture:
  - MLP with residual skip connection for more stable gradient flow at the split point
  - Input: 33 engineered tabular features (from feature_engineering.py)
  - Output: 64-dimensional split-point activation tensor

The residual (skip) connection ensures that raw feature information can bypass
the two linear layers — this prevents the vanishing gradient problem that occurs
when activations at the split point are near-zero, which would starve the client
model of gradient signal from the server.

Split design for TON-IoT:
  CLIENT: fc1(33→128) + fc2(128→64) + shortcut(33→64)  →  64-dim activation
  SERVER: fc3(64→32) + out(32→num_classes)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Dimension of the split-point activation vector
SPLIT_DIM: int = 64

# Number of raw tabular features produced by feature_engineering.py
N_INPUT_FEATURES: int = 33


class TONIoT_ClientModel(nn.Module):
    """
    Client-side MLP with residual skip connection.

    Processes the 33-dimensional engineered feature vector and produces a
    64-dimensional activation at the split point.  The activation is sent
    to the server; raw feature values never leave the client.

    Parameters
    ----------
    in_features : int
        Number of input features (default 33, from feature_engineering.py).
    split_dim : int
        Dimensionality of the split-point activation (default 64).

    Notes
    -----
    Uses BatchNorm1d (safe for tabular data — each batch has multiple samples).
    Unlike the ECG model (which uses LayerNorm for image batches), BatchNorm1d
    is standard for tabular MLP clients in the SplitFed literature.
    """

    def __init__(
        self,
        in_features: int = N_INPUT_FEATURES,
        split_dim: int = SPLIT_DIM,
    ):
        super().__init__()
        self.in_features = in_features
        self.split_dim = split_dim

        # Main branch: two linear layers with batch normalisation
        self.fc1 = nn.Linear(in_features, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, split_dim)
        self.bn2 = nn.BatchNorm1d(split_dim)

        # Skip / shortcut connection: projects raw input directly to split_dim
        self.shortcut = nn.Linear(in_features, split_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through client-side MLP.

        Parameters
        ----------
        x : torch.Tensor, shape (B, in_features)
            Batch of engineered tabular feature vectors.

        Returns
        -------
        activation : torch.Tensor, shape (B, split_dim)
            Split-point activation.  Detach and send to server.
        """
        # Main branch
        h = F.relu(self.bn1(self.fc1(x)))
        h = self.bn2(self.fc2(h))

        # Residual: skip connection from raw input to split_dim
        skip = self.shortcut(x)

        # Combine: element-wise addition + ReLU
        return F.relu(h + skip)


def build_toniot_client_model(
    in_features: int = N_INPUT_FEATURES,
    split_dim: int = SPLIT_DIM,
    device: str | None = None,
) -> tuple[TONIoT_ClientModel, str]:
    """
    Convenience factory for the TON-IoT client model.

    Returns
    -------
    model : TONIoT_ClientModel
    device : str
    """
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TONIoT_ClientModel(in_features=in_features, split_dim=split_dim).to(resolved)
    return model, resolved

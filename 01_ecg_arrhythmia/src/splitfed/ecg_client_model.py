"""
ecg_client_model.py
-------------------
CLIENT-SIDE model: the first portion of EfficientNet-B4 (or B0 for prototype).

In SplitFed the full deep network is cut at a chosen "split layer."
Everything up to that layer runs on the CLIENT (where raw ECG data lives).
The intermediate activation tensor (NOT the raw ECG) is sent to the server.

EfficientNet-B4 internal structure (torchvision):
  model.features[0]          Conv2d stem
  model.features[1]          MBConv block group 1
  model.features[2]          MBConv block group 2
  model.features[3]          MBConv block group 3
  model.features[4]          MBConv block group 4   ← DEFAULT SPLIT POINT
  model.features[5]          MBConv block group 5
  model.features[6]          MBConv block group 6
  model.features[7]          MBConv block group 7
  model.features[8]          Conv2d top
  model.avgpool              Global Average Pooling
  model.classifier           (replaced by Identity in existing pipeline)

Split at features[0:SPLIT_IDX] on client, features[SPLIT_IDX:] on server.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


# Default split index (0-indexed into model.features).
# 4 means client runs features[0..3], server runs features[4..8] + avgpool.
DEFAULT_SPLIT_IDX: int = 4


def _get_efficientnet(model_name: str):
    """Load a torchvision EfficientNet with its default ImageNet weights."""
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        base = models.efficientnet_b0(weights=weights)
    elif model_name == "efficientnet_b4":
        weights = models.EfficientNet_B4_Weights.DEFAULT
        base = models.efficientnet_b4(weights=weights)
    else:
        raise ValueError(f"Unsupported EfficientNet variant: {model_name}")
    return base


class ECGClientModel(nn.Module):
    """
    Client-side model: runs EfficientNet feature blocks [0 .. split_idx-1].

    The forward pass produces an intermediate activation map that is detached
    and sent to the server.  The raw ECG scalogram image NEVER leaves the client.

    Parameters
    ----------
    model_name : str
        'efficientnet_b0' or 'efficientnet_b4'
    split_idx : int
        Which feature-block index to cut at (default = 4).
    freeze_early_layers : bool
        If True, the first two feature groups are frozen (not updated during
        federation).  Useful when training data per client is small.
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b4",
        split_idx: int = DEFAULT_SPLIT_IDX,
        freeze_early_layers: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.split_idx = split_idx

        base = _get_efficientnet(model_name)

        # Keep only features[0 .. split_idx-1] on the client side.
        self.client_features = nn.Sequential(
            *list(base.features.children())[:split_idx]
        )

        if freeze_early_layers and split_idx > 2:
            # Freeze the very first two blocks (stem + first MBConv group).
            # These contain generic ImageNet texture detectors; we do not need
            # to federate them — saves communication cost.
            for param in list(self.client_features.children())[:2]:
                for p in param.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the client-side feature blocks.

        Parameters
        ----------
        x : torch.Tensor
            Batch of scalogram images, shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Intermediate activation map at the split point.
            Shape varies by model and split_idx; e.g. for B4 split at 4:
            approximately (B, 56, H//8, W//8).
        """
        return self.client_features(x)


def build_client_model(
    model_name: str = "efficientnet_b4",
    split_idx: int = DEFAULT_SPLIT_IDX,
    device: str | None = None,
    freeze_early_layers: bool = True,
) -> tuple[ECGClientModel, str]:
    """
    Convenience factory: builds and moves ECGClientModel to `device`.

    Returns
    -------
    model : ECGClientModel
    device : str  ('cuda' or 'cpu')
    """
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGClientModel(
        model_name=model_name,
        split_idx=split_idx,
        freeze_early_layers=freeze_early_layers,
    ).to(resolved)
    return model, resolved


def infer_activation_shape(
    model_name: str = "efficientnet_b4",
    split_idx: int = DEFAULT_SPLIT_IDX,
    target_size: tuple[int, int] = (380, 380),
    device: str = "cpu",
) -> tuple[int, ...]:
    """
    Run a dummy forward pass to determine the activation shape at split_idx.
    Useful for building the server-side input dimensions.
    """
    client, dev = build_client_model(
        model_name=model_name,
        split_idx=split_idx,
        device=device,
        freeze_early_layers=False,
    )
    client.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, *target_size, device=dev)
        out = client(dummy)
    return tuple(out.shape[1:])   # exclude batch dimension

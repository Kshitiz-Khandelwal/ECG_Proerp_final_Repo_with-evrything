"""
ecg_server_model.py
-------------------
SERVER-SIDE model: the remaining EfficientNet blocks + a neural classifier head.

The server receives the ACTIVATION TENSOR (not raw ECG data) from each client,
completes the forward pass, computes cross-entropy loss, backpropagates, and
returns the gradient at the split point back to the client.

This replaces the LightGBM+Scaler+PCA stack of the existing pipeline with a
fully differentiable neural head so that true end-to-end backpropagation
through the split point is possible — a requirement of proper SplitFed.

Architecture on the server:
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  EfficientNet remaining features[split_idx .. 8]                         │
  │  → AvgPool → flatten  (1792-dim for B4, 1280-dim for B0)                 │
  │                                                                           │
  │  + 17 handcrafted clinical features (concatenated after flatten)          │
  │                                                                           │
  │  ECGNeuralHead (Improved plan §1.5 — LayerNorm + GELU):                  │
  │    Linear(embedding_dim + 17 → 512) → LayerNorm → GELU → Dropout(0.3)   │
  │    Linear(512 → 128) → LayerNorm → GELU → Dropout(0.2)                   │
  │    Linear(128 → num_classes)                                              │
  └──────────────────────────────────────────────────────────────────────────┘

The 17 handcrafted features are tiny (17 floats) and are sent along with the
activation tensor.  They are NOT raw ECG — they are derived statistical
summaries computed locally on the client.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


# Number of handcrafted ECG features from handcrafted_features_v2.py
N_HANDCRAFTED_FEATURES: int = 17

# Number of clinical classification targets
N_CLASSES: int = 3   # 0=Normal, 1=Arrhythmia, 2=Other/Unknown


def _get_efficientnet_remaining_features(model_name: str, split_idx: int) -> tuple[nn.Module, nn.Module, int]:
    """
    Extract the server-side EfficientNet layers and infer embedding dimension.

    Returns
    -------
    server_features : nn.Sequential
        feature blocks [split_idx .. 8]
    avgpool : nn.AdaptiveAvgPool2d
        global average pool from the original model
    embedding_dim : int
        output dimensionality after global average pool + flatten
    """
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        base = models.efficientnet_b0(weights=weights)
        embedding_dim = 1280
    elif model_name == "efficientnet_b4":
        weights = models.EfficientNet_B4_Weights.DEFAULT
        base = models.efficientnet_b4(weights=weights)
        embedding_dim = 1792
    else:
        raise ValueError(f"Unsupported EfficientNet variant: {model_name}")

    feature_blocks = list(base.features.children())
    server_feature_blocks = nn.Sequential(*feature_blocks[split_idx:])
    avgpool = base.avgpool   # AdaptiveAvgPool2d(1)
    return server_feature_blocks, avgpool, embedding_dim


class ECGNeuralHead(nn.Module):
    """
    Drop-in differentiable replacement for the LightGBM classifier.

    Uses LayerNorm instead of BatchNorm — BatchNorm statistics are computed
    per-batch and can leak information about batch contents to the server;
    LayerNorm operates per-sample and is safer in a federated context.
    GELU is used instead of ReLU for smoother gradients.

    Parameters
    ----------
    in_features : int
        embedding_dim + n_handcrafted (e.g. 1792 + 17 = 1809 for B4)
    num_classes : int
        Number of output classes (3 for ECG: Normal/Arrhythmia/Other)
    """

    def __init__(self, in_features: int, num_classes: int = 3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, deep_emb: torch.Tensor, clinical_features: torch.Tensor) -> torch.Tensor:
        x = torch.cat([deep_emb, clinical_features], dim=1)
        return self.head(x)


class ECGServerModel(nn.Module):
    """
    Server-side model for SplitFed ECG classification.

    Receives:
      fx_client   : activation tensor from client  (B, C, H, W) at split point
      handcrafted : 17-dim clinical feature tensor  (B, 17)

    Returns:
      logits : (B, num_classes)  — cross-entropy input, NOT softmax

    Notes
    -----
    The classifier head uses LayerNorm + GELU (ECGNeuralHead) instead of
    BatchNorm + ReLU for better privacy and gradient stability in federated
    settings (see improved plan §1.5).
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b4",
        split_idx: int = 4,
        num_classes: int = N_CLASSES,
        n_handcrafted: int = N_HANDCRAFTED_FEATURES,
    ):
        super().__init__()
        self.model_name = model_name
        self.split_idx = split_idx
        self.num_classes = num_classes
        self.n_handcrafted = n_handcrafted

        server_feats, avgpool, embedding_dim = _get_efficientnet_remaining_features(
            model_name, split_idx
        )
        self.embedding_dim = embedding_dim

        self.server_features = server_feats
        self.avgpool = avgpool

        # ECGNeuralHead: LayerNorm + GELU, per-sample norm for privacy
        fused_dim = embedding_dim + n_handcrafted
        self.fusion_head = ECGNeuralHead(in_features=fused_dim, num_classes=num_classes)

    def forward(
        self,
        fx_client: torch.Tensor,
        handcrafted: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        fx_client : torch.Tensor, shape (B, C, H, W)
            Activation tensor received from the client at the split point.
            requires_grad must be True so gradients can flow back to the client.
        handcrafted : torch.Tensor, shape (B, n_handcrafted)
            17 clinical features extracted locally on the client.

        Returns
        -------
        logits : torch.Tensor, shape (B, num_classes)
        """
        # Complete EfficientNet forward pass
        x = self.server_features(fx_client)   # (B, channels, h, w)
        x = self.avgpool(x)                    # (B, channels, 1, 1)
        x = torch.flatten(x, 1)               # (B, embedding_dim)

        # ECGNeuralHead handles concat + LayerNorm + GELU classifier
        logits = self.fusion_head(x, handcrafted)  # (B, num_classes)
        return logits


def build_server_model(
    model_name: str = "efficientnet_b4",
    split_idx: int = 4,
    device: str | None = None,
) -> tuple["ECGServerModel", str]:
    """
    Convenience factory: builds and moves ECGServerModel to `device`.

    Returns
    -------
    model : ECGServerModel
    device : str
    """
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGServerModel(
        model_name=model_name,
        split_idx=split_idx,
    ).to(resolved)
    return model, resolved

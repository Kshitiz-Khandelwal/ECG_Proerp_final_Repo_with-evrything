"""
tools/profile_cut_layers.py
---------------------------
Cut layer profiling script for EfficientNet-based SplitFed.

Profiles all candidate split points in EfficientNet-B0 or B4 and reports:
  - Activation shape at each split point
  - Activation size in KB (bytes that would be sent client → server)
  - Approximate client-side compute time (ms) per batch

This helps choose the optimal split layer before committing to training.
The improved plan (§1.1) recommends choosing the split where communication
size is minimised while client compute stays under ~200ms (simulated IoT budget).

Privacy guidance (AAAI 2025 / BESplit 2025):
  Earlier split = activation closer to raw input = more leakage risk
  Later split   = larger activation tensor = less leakage but more bytes

Usage
-----
  python tools/profile_cut_layers.py --model efficientnet_b0
  python tools/profile_cut_layers.py --model efficientnet_b4 --input-size 380

Output
------
  A table printed to stdout + saved to tools/cut_layer_profile.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

# Ensure project src is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn as nn
from torchvision import models


# ──────────────────────────────────────────────────────────────────────────────
# Build split models
# ──────────────────────────────────────────────────────────────────────────────

def build_backbone(model_name: str) -> tuple[nn.Sequential, int]:
    """Load EfficientNet and return its feature blocks + embedding dim."""
    if model_name == "efficientnet_b0":
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        embedding_dim = 1280
    elif model_name == "efficientnet_b4":
        base = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)
        embedding_dim = 1792
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return base, embedding_dim


def profile_split_point(
    base_model,
    split_idx: int,
    dummy_input: torch.Tensor,
    n_warmup: int = 3,
    n_runs: int = 10,
    device: str = "cpu",
) -> dict:
    """
    Profile client-side compute + activation size for a given split_idx.

    Parameters
    ----------
    base_model : EfficientNet model
    split_idx : int
        Number of feature blocks to assign to the client (0-indexed).
        Client runs model.features[0 .. split_idx-1].
    dummy_input : torch.Tensor
        Batch of dummy images, shape (B, 3, H, W).
    n_warmup : int
        Warm-up forward passes (ignored from timing).
    n_runs : int
        Timed forward passes to average.
    device : str

    Returns
    -------
    dict with keys: split_idx, activation_shape, activation_kb,
                    activation_mb, client_ms_mean, client_ms_std,
                    leakage_risk (qualitative)
    """
    feature_blocks = list(base_model.features.children())
    if split_idx == 0:
        # Trivial: no client computation — send raw image
        act = dummy_input
        client_ms = 0.0
        std_ms = 0.0
    else:
        client_model = nn.Sequential(*feature_blocks[:split_idx]).to(device).eval()
        dummy = dummy_input.to(device)

        # Warm-up
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = client_model(dummy)

        # Timed runs
        times = []
        with torch.no_grad():
            for _ in range(n_runs):
                t0 = time.perf_counter()
                act = client_model(dummy)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000)  # ms

        client_ms = sum(times) / len(times)
        std_ms = (sum((t - client_ms) ** 2 for t in times) / len(times)) ** 0.5

    # Activation stats
    act_shape = tuple(act.shape[1:])   # exclude batch
    act_numel = act[0].numel()
    act_kb = act_numel * 4 / 1024      # float32 = 4 bytes
    act_mb = act_kb / 1024

    # Qualitative privacy risk: earlier split = closer to raw = more risky
    if split_idx <= 2:
        leakage_risk = "HIGH (activation close to raw input)"
    elif split_idx <= 4:
        leakage_risk = "MEDIUM"
    else:
        leakage_risk = "LOW (deep abstract features)"

    return {
        "split_idx": split_idx,
        "activation_shape": str(act_shape),
        "activation_kb": round(act_kb, 1),
        "activation_mb": round(act_mb, 3),
        "client_ms_mean": round(client_ms, 1),
        "client_ms_std": round(std_ms, 2),
        "leakage_risk": leakage_risk,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run_profile(model_name: str, input_size: int, batch_size: int, device: str) -> list[dict]:
    print(f"\n{'='*70}")
    print(f"  Cut Layer Profile: {model_name}  input={input_size}x{input_size}  batch={batch_size}")
    print(f"  Device: {device}")
    print(f"{'='*70}\n")

    base_model, _ = build_backbone(model_name)
    base_model.eval()
    n_blocks = len(list(base_model.features.children()))

    dummy = torch.randn(batch_size, 3, input_size, input_size)

    results = []
    for split_idx in range(n_blocks + 1):
        r = profile_split_point(base_model, split_idx, dummy, device=device)
        results.append(r)

        compute_flag = ""
        if r["client_ms_mean"] > 200:
            compute_flag = "  ← SLOW (>200ms IoT budget)"
        elif r["client_ms_mean"] == 0.0:
            compute_flag = "  (no client compute)"

        print(
            f"  split_idx={split_idx:2d} | "
            f"shape={r['activation_shape']:20s} | "
            f"{r['activation_kb']:8.1f} KB | "
            f"{r['client_ms_mean']:6.1f} ms{compute_flag}"
        )
        print(f"              privacy risk: {r['leakage_risk']}")
        print()

    return results


def save_csv(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"  Saved profile to {path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile EfficientNet cut layers: activation size vs compute time"
    )
    parser.add_argument("--model", default="efficientnet_b0",
                        choices=["efficientnet_b0", "efficientnet_b4"])
    parser.add_argument("--input-size", type=int, default=224,
                        help="Input image size (224 for B0, 380 for B4)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for profiling (1 = single IoT device)")
    parser.add_argument("--device", default="cpu",
                        choices=["cpu", "cuda"])
    parser.add_argument("--output", default=None,
                        help="CSV output path (default: tools/cut_layer_profile.csv)")
    args = parser.parse_args()

    results = run_profile(args.model, args.input_size, args.batch_size, args.device)

    out_path = Path(args.output) if args.output else (
        Path(__file__).parent / "cut_layer_profile.csv"
    )
    save_csv(results, out_path)

    # Print recommendation
    float32_results = [r for r in results if r["client_ms_mean"] <= 200 or r["split_idx"] == 0]
    if float32_results:
        # Find smallest activation among fast-enough splits
        fastest = min(float32_results[1:] or float32_results,
                      key=lambda r: r["activation_kb"])
        print(
            f"\n  RECOMMENDATION: split_idx={fastest['split_idx']} "
            f"({fastest['activation_kb']} KB, {fastest['client_ms_mean']} ms client compute)"
        )
        print("  (Smallest activation among splits with ≤200ms client compute time)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

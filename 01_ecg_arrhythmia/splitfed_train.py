"""
splitfed_train.py
-----------------
Main SplitFed (SFLv1 / SFLv2) training simulation for ECG Arrhythmia Classification.

This is the top-level script that adapts the SplitFed paper's training loop
(from SFLV1_ResNet_HAM10000.py) to the Healthcare ECG project.

Architecture recap
------------------
  CLIENT  →  EfficientNet first half (features[0..split_idx-1])
             + 17 handcrafted clinical features
  SERVER  →  EfficientNet second half (features[split_idx..8]) + neural head
  FEDERATION → FedAvg on client weights (always)
               FedAvg on server weights (SFLv1 only)

Usage
-----
  # Quick smoke test (b0, 3 clients, 5 rounds, 100 records)
  python splitfed_train.py

  # Full experiment (b4, 3 clients, 20 rounds, 300 records)
  python splitfed_train.py --rounds 20 --max-records 300 --model efficientnet_b4

  # Non-IID partition
  python splitfed_train.py --partition noniid

Outputs
-------
  outputs/splitfed/<experiment_tag>/
    training_metrics.csv    — per-round acc and loss
    final_client_model.pt   — global client model state_dict
    final_server_model.pt   — global server model state_dict
    convergence_plot.png    — train/test accuracy curves per round
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models

from config import CONFIG
from ecg_io import discover_records
from reproducibility import set_global_seed

from splitfed.data_partition import (
    partition_iid,
    partition_noniid,
    partition_noniid_dirichlet,
    print_shard_summary,
)
from splitfed.ecg_client_model import build_client_model, DEFAULT_SPLIT_IDX
from splitfed.ecg_server_model import build_server_model
from splitfed.fed_avg import fed_avg
from splitfed.sfl_client import ECGSFLClient
from splitfed.sfl_server import (
    reset_server_state,
    get_global_server_model,
    get_round_metrics,
)
from splitfed_config import SFL_CONFIG, SplitFedConfig


LABEL_NAMES = {0: "Normal", 1: "Arrhythmia", 2: "Other / Unknown"}


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def print_banner(cfg: SplitFedConfig) -> None:
    print()
    print("=" * 65)
    print(f"  SplitFed ECG Arrhythmia Classification — {cfg.sfl_version.upper()}")
    print("=" * 65)
    print(f"  Model           : {cfg.model_name}")
    print(f"  Split layer idx : {cfg.split_layer_idx}")
    print(f"  Clients         : {cfg.num_clients}")
    print(f"  Rounds          : {cfg.rounds}")
    print(f"  Local epochs    : {cfg.local_epochs}")
    print(f"  Partition       : {cfg.partition_strategy}")
    print(f"  Max records     : {cfg.max_records}")
    print(f"  Batch size      : {cfg.batch_size}")
    print(f"  Learning rate   : {cfg.learning_rate}")
    print(f"  Seed            : {cfg.seed}")
    print(f"  Output dir      : {cfg.results_dir}")
    print("=" * 65)
    print()


def get_efficientnet_transform(model_name: str):
    """Return the standard ImageNet normalisation transform for EfficientNet."""
    if model_name == "efficientnet_b4":
        weights = models.EfficientNet_B4_Weights.DEFAULT
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT
    return weights.transforms()


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rounds = list(range(1, len(metrics["acc_train"]) + 1))
    df = pd.DataFrame({
        "round": rounds,
        "acc_train": metrics["acc_train"],
        "loss_train": metrics["loss_train"],
        "acc_test": metrics["acc_test"],
        "loss_test": metrics["loss_test"],
    })
    df.to_csv(path, index=False)
    print(f"  Saved metrics → {path}")


def plot_convergence(metrics: dict, path: Path, sfl_version: str) -> None:
    """Save a convergence curve plot (acc train vs acc test per round)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rounds = range(1, len(metrics["acc_train"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].plot(rounds, metrics["acc_train"], "b-o", label="Train Acc", markersize=4)
        axes[0].plot(rounds, metrics["acc_test"], "r-s", label="Test Acc", markersize=4)
        axes[0].set_xlabel("Round")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title(f"{sfl_version.upper()} — Accuracy per Round")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(rounds, metrics["loss_train"], "b-o", label="Train Loss", markersize=4)
        axes[1].plot(rounds, metrics["loss_test"], "r-s", label="Test Loss", markersize=4)
        axes[1].set_xlabel("Round")
        axes[1].set_ylabel("Loss")
        axes[1].set_title(f"{sfl_version.upper()} — Loss per Round")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved convergence plot → {path}")
    except ImportError:
        print("  (matplotlib not available — skipping convergence plot)")


# ──────────────────────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────────────────────
def run_splitfed(cfg: SplitFedConfig) -> dict:
    """
    Run the full SplitFed training simulation.

    Returns the collected metrics dict (same as get_round_metrics()).
    """
    set_global_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # ── 1. Load records ────────────────────────────────────────────────────────
    print(f"  Discovering ECG records (limit={cfg.max_records}) ...")
    records = discover_records(CONFIG.raw_dataset_dir, limit=cfg.max_records)
    print(f"  Found {len(records)} records.")

    # ── 2. Partition data among clients ────────────────────────────────────────
    print(f"  Partitioning data ({cfg.partition_strategy}, {cfg.num_clients} clients) ...")
    if cfg.partition_strategy == "noniid":
        shards = partition_noniid(
            records, cfg.num_clients, seed=cfg.seed, test_fraction=cfg.test_fraction
        )
    elif cfg.partition_strategy == "dirichlet":
        shards = partition_noniid_dirichlet(
            records, cfg.num_clients,
            alpha=cfg.dirichlet_alpha,
            seed=cfg.seed,
            test_fraction=cfg.test_fraction,
        )
    else:
        shards = partition_iid(
            records, cfg.num_clients, seed=cfg.seed, test_fraction=cfg.test_fraction
        )
    print_shard_summary(shards, label_names=LABEL_NAMES)

    # ── 3. Build global models ─────────────────────────────────────────────────
    print(f"\n  Building models (split_layer_idx={cfg.split_layer_idx}) ...")
    net_glob_client, _ = build_client_model(
        model_name=cfg.model_name,
        split_idx=cfg.split_layer_idx,
        device=device,
        freeze_early_layers=cfg.freeze_early_client_layers,
    )
    net_glob_server, _ = build_server_model(
        model_name=cfg.model_name,
        split_idx=cfg.split_layer_idx,
        device=device,
    )
    print(f"  Client model params: {sum(p.numel() for p in net_glob_client.parameters() if p.requires_grad):,}")
    print(f"  Server model params: {sum(p.numel() for p in net_glob_server.parameters() if p.requires_grad):,}")

    # ── 4. Initialise server-side global state ─────────────────────────────────
    reset_server_state(net_glob_server, num_clients=cfg.num_clients, sfl_version=cfg.sfl_version)

    transform = get_efficientnet_transform(cfg.model_name)
    criterion = nn.CrossEntropyLoss()

    # ── 5. Federation training loop (mirrors paper's main loop) ────────────────
    print(f"\n  Starting {cfg.rounds} federation rounds ...\n")
    w_glob_client = net_glob_client.state_dict()

    for round_idx in range(cfg.rounds):
        t0 = time.perf_counter()

        m = max(1, int(cfg.client_fraction * cfg.num_clients))
        selected = np.random.choice(range(cfg.num_clients), m, replace=False)

        w_locals_client: list[dict] = []
        total_bytes_round: int = 0

        for cid in selected:
            shard = shards[cid]

            client = ECGSFLClient(
                client_id=cid,
                records=records,
                train_indices=shard.train_indices,
                test_indices=shard.test_indices,
                target_size=cfg.target_size,
                device=device,
                transform=transform,
                batch_size=cfg.batch_size,
                local_ep=cfg.local_epochs,
                lr=cfg.learning_rate,
                alpha_nopeek=cfg.alpha_nopeek,
                sigma_noise=cfg.sigma_noise,
                mu_fedprox=cfg.mu_fedprox,
                use_quantization=cfg.use_quantization,
            )

            # Frozen global copy for FedProx penalty
            net_glob_frozen = copy.deepcopy(net_glob_client).to(device)

            # ── CLIENT trains with its local shard ──────────────────────────
            w_client, round_stats = client.train(
                net=copy.deepcopy(net_glob_client).to(device),
                net_glob_frozen=net_glob_frozen,
                criterion=criterion,
                lr=cfg.learning_rate,
            )
            w_locals_client.append(copy.deepcopy(w_client))
            total_bytes_round += round_stats["bytes_sent_this_round"]

            # ── CLIENT evaluates on its local test shard ─────────────────────
            client.evaluate(
                net=copy.deepcopy(net_glob_client).to(device),
                ell=round_idx,
                criterion=criterion,
            )

        # ── FedAvg on CLIENT-side weights ──────────────────────────────────────
        print(f"\n  [FedServer] Round {round_idx+1}: FedAvg on {len(w_locals_client)} client models")
        w_glob_client = fed_avg(w_locals_client)
        net_glob_client.load_state_dict(w_glob_client)

        elapsed = time.perf_counter() - t0
        comm_mb = total_bytes_round / 1e6
        print(f"  Round {round_idx+1}/{cfg.rounds} | {elapsed:.1f}s | comm={comm_mb:.2f} MB")
        print()

    # ── 6. Collect final metrics ───────────────────────────────────────────────
    metrics = get_round_metrics()
    net_glob_server_final = get_global_server_model()

    # ── 7. Save outputs ────────────────────────────────────────────────────────
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    save_metrics(metrics, cfg.results_csv)
    plot_convergence(
        metrics,
        cfg.results_dir / "convergence_plot.png",
        sfl_version=cfg.sfl_version,
    )

    if cfg.save_model:
        torch.save(net_glob_client.state_dict(), cfg.client_model_path)
        torch.save(net_glob_server_final.state_dict(), cfg.server_model_path)
        print(f"  Saved client model → {cfg.client_model_path}")
        print(f"  Saved server model → {cfg.server_model_path}")

    # ── 8. Final summary ───────────────────────────────────────────────────────
    if metrics["acc_test"]:
        final_test_acc = metrics["acc_test"][-1]
        best_test_acc = max(metrics["acc_test"])
        print()
        print("=" * 65)
        print(f"  TRAINING COMPLETE — {cfg.sfl_version.upper()}")
        print(f"  Final round test accuracy : {final_test_acc:.2f}%")
        print(f"  Best round test accuracy  : {best_test_acc:.2f}%")
        print(f"  Rounds completed          : {len(metrics['acc_test'])}")
        print("=" * 65)

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SplitFed ECG training simulation (SFLv1 / SFLv2)"
    )
    parser.add_argument("--model", default=SFL_CONFIG.model_name,
                        choices=["efficientnet_b0", "efficientnet_b4"],
                        help="EfficientNet variant to use")
    parser.add_argument("--split-layer", type=int, default=SFL_CONFIG.split_layer_idx,
                        help="EfficientNet feature block index to split at (0-8)")
    parser.add_argument("--clients", type=int, default=SFL_CONFIG.num_clients,
                        help="Number of simulated federated clients")
    parser.add_argument("--rounds", type=int, default=SFL_CONFIG.rounds,
                        help="Global communication rounds")
    parser.add_argument("--local-epochs", type=int, default=SFL_CONFIG.local_epochs,
                        help="Local training epochs per client per round")
    parser.add_argument("--max-records", type=int, default=SFL_CONFIG.max_records,
                        help="Total ECG records to load")
    parser.add_argument("--batch-size", type=int, default=SFL_CONFIG.batch_size,
                        help="Batch size per client")
    parser.add_argument("--lr", type=float, default=SFL_CONFIG.learning_rate,
                        help="Learning rate")
    parser.add_argument("--partition", default=SFL_CONFIG.partition_strategy,
                        choices=["iid", "noniid", "dirichlet"],
                        help="Data partition strategy (dirichlet requires --alpha)")
    parser.add_argument("--alpha", type=float, default=SFL_CONFIG.dirichlet_alpha,
                        help="Dirichlet concentration (partition=dirichlet only)")
    parser.add_argument("--sfl-version", default=SFL_CONFIG.sfl_version,
                        choices=["v1", "v2"],
                        help="SFLv1 (per-client server copy) or SFLv2 (shared server)")
    parser.add_argument("--alpha-nopeek", type=float, default=SFL_CONFIG.alpha_nopeek,
                        help="NoPeek DC loss weight (0 = disabled)")
    parser.add_argument("--sigma-noise", type=float, default=SFL_CONFIG.sigma_noise,
                        help="Gaussian noise std on activations (0 = disabled)")
    parser.add_argument("--mu-fedprox", type=float, default=SFL_CONFIG.mu_fedprox,
                        help="FedProx proximal coefficient (0 = pure FedAvg)")
    parser.add_argument("--quantize", action="store_true", default=SFL_CONFIG.use_quantization,
                        help="Enable 8-bit activation quantization (4x comm saving)")
    parser.add_argument("--seed", type=int, default=SFL_CONFIG.seed)
    parser.add_argument("--tag", default=SFL_CONFIG.experiment_tag,
                        help="Experiment tag used in output directory name")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    cfg = SplitFedConfig(
        model_name=args.model,
        split_layer_idx=args.split_layer,
        num_clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        max_records=args.max_records,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        partition_strategy=args.partition,
        dirichlet_alpha=args.alpha,
        sfl_version=args.sfl_version,
        alpha_nopeek=args.alpha_nopeek,
        sigma_noise=args.sigma_noise,
        mu_fedprox=args.mu_fedprox,
        use_quantization=args.quantize,
        seed=args.seed,
        experiment_tag=args.tag,
    )

    print_banner(cfg)
    metrics = run_splitfed(cfg)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

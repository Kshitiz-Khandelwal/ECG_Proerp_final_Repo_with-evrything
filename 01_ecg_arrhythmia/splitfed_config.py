"""
splitfed_config.py
------------------
Configuration for the SplitFed ECG simulation experiment.

Adjust these values before running splitfed_train.py.
All SplitFed-specific settings live here to keep them separate from the
main pipeline CONFIG (config.py) which governs the existing centralised
LightGBM pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SplitFedConfig:
    # ── Model ──────────────────────────────────────────────────────────────────
    # 'efficientnet_b0' (faster, smaller) or 'efficientnet_b4' (production quality)
    # Use b0 for quick verification runs; b4 to compare against existing results.
    model_name: str = "efficientnet_b0"

    # Which EfficientNet feature-block index to cut at (0-indexed into model.features).
    # 0-3  → client does very little work (tiny activation map sent to server)
    # 4    → balanced split (default, ~mid-network)
    # 5-8  → client does most of the work (larger activation map)
    split_layer_idx: int = 4

    # ── Federation ─────────────────────────────────────────────────────────────
    num_clients: int = 3          # number of simulated federated clients
    rounds: int = 20              # global communication rounds
    local_epochs: int = 1         # local epochs per round per client (paper default = 1)
    client_fraction: float = 1.0  # fraction of clients that participate per round

    # SFLv1 = separate server copies per client + FedAvg on server weights
    # SFLv2 = single shared server model, no FedAvg on server
    sfl_version: str = "v1"

    # ── Data ───────────────────────────────────────────────────────────────────
    # 'iid'       = stratified random split (uniform class distribution per client)
    # 'noniid'    = label-skewed (each client has one dominant class)
    # 'dirichlet' = Dirichlet(alpha) Non-IID (standard in 2024-2025 SplitFed papers)
    partition_strategy: str = "iid"
    max_records: int = 300        # total records to use (keep small for quick runs)
    test_fraction: float = 0.20   # fraction of each client shard held out for local test
    seed: int = 42

    # ── Training ───────────────────────────────────────────────────────────────
    learning_rate: float = 1e-4
    batch_size: int = 8
    freeze_early_client_layers: bool = True

    # ── Privacy Defences (Improved Plan §1.2 / §1.6) ───────────────────────────
    # NoPeek distance correlation penalty weight.
    # 0.0 = disabled. 0.1–0.5 recommended for healthcare ECG.
    # Reference: Vepakomma et al. 2020
    alpha_nopeek: float = 0.0

    # Gaussian noise std-dev added to smashed activations before server.
    # 0.0 = disabled. Sweep: 0.001, 0.01, 0.05.
    # Reference: Scientific Reports Dec 2025 (DP for healthcare SplitFed)
    sigma_noise: float = 0.0

    # 8-bit activation quantization (4× communication saving).
    # Reference: SplitFedZip, arXiv:2412.17150
    use_quantization: bool = False

    # ── FedProx (Improved Plan §1.4) ───────────────────────────────────────────
    # FedProx proximal term coefficient. 0.0 = pure FedAvg.
    # 0.01 is the paper default; sweep 0.001, 0.01, 0.1.
    # Reference: Li et al. 2020 (ICLR)
    mu_fedprox: float = 0.0

    # ── Non-IID Dirichlet (Improved Plan §1.3) ─────────────────────────────────
    # Dirichlet concentration parameter for Non-IID partition.
    # Only used when partition_strategy == 'dirichlet'.
    # 0.5 = standard in FL literature, 0.1 = extreme Non-IID.
    dirichlet_alpha: float = 0.5

    # ── Output ─────────────────────────────────────────────────────────────────
    output_dir: Path = field(
        default_factory=lambda: PROJECT_DIR / "outputs" / "splitfed"
    )
    save_model: bool = True
    experiment_tag: str = "sflv1_b0_iid_300"

    @property
    def results_dir(self) -> Path:
        return self.output_dir / self.experiment_tag

    @property
    def results_csv(self) -> Path:
        return self.results_dir / "training_metrics.csv"

    @property
    def client_model_path(self) -> Path:
        return self.results_dir / "final_client_model.pt"

    @property
    def server_model_path(self) -> Path:
        return self.results_dir / "final_server_model.pt"

    @property
    def target_size(self) -> tuple[int, int]:
        if self.model_name == "efficientnet_b4":
            return (380, 380)
        return (224, 224)    # b0 and others


# ── Default configuration (use this in splitfed_train.py) ──────────────────────
SFL_CONFIG = SplitFedConfig()

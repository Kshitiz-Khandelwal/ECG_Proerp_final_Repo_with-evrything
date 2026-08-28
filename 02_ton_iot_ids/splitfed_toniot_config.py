"""
splitfed_toniot_config.py
-------------------------
Configuration for the SplitFed TON-IoT simulation experiment.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SplitFedTONIoTConfig:
    # ── Task ──────────────────────────────────────────────────────────────────
    # 'binary' (benign vs attack) or 'multiclass' (9 attack types + benign)
    task: str = "binary"

    # ── Model ──────────────────────────────────────────────────────────────────
    split_dim: int = 64
    in_features: int = 33

    # ── Federation ─────────────────────────────────────────────────────────────
    num_clients: int = 3          # number of simulated federated clients
    rounds: int = 20              # global communication rounds
    local_epochs: int = 1         # local epochs per round per client
    client_fraction: float = 1.0  # fraction of clients that participate per round

    # SFLv1 = separate server copies per client + FedAvg on server weights
    # SFLv2 = single shared server model, no FedAvg on server
    sfl_version: str = "v1"

    # ── Data ───────────────────────────────────────────────────────────────────
    # 'iid'       = stratified random split
    # 'noniid'    = label-skewed (each client has one dominant class)
    # 'dirichlet' = Dirichlet(alpha) Non-IID
    partition_strategy: str = "iid"
    max_records: int = 5000       # total records to use (keep small for training check)
    test_fraction: float = 0.20   # fraction of each client shard held out for local test
    seed: int = 42

    # ── Training ───────────────────────────────────────────────────────────────
    learning_rate: float = 1e-3
    batch_size: int = 64

    # ── Privacy Defences ───────────────────────────────────────────────────────
    # NoPeek distance correlation penalty weight.
    alpha_nopeek: float = 0.0

    # Gaussian noise std-dev added to smashed activations before server.
    sigma_noise: float = 0.0

    # 8-bit activation quantization (4x communication saving).
    use_quantization: bool = False

    # ── FedProx ────────────────────────────────────────────────────────────────
    # FedProx proximal term coefficient. 0.0 = pure FedAvg.
    mu_fedprox: float = 0.0

    # ── Non-IID Dirichlet ──────────────────────────────────────────────────────
    # Dirichlet concentration parameter for Non-IID partition.
    dirichlet_alpha: float = 0.3

    # ── Output ─────────────────────────────────────────────────────────────────
    output_dir: Path = field(
        default_factory=lambda: PROJECT_DIR / "outputs" / "splitfed"
    )
    save_model: bool = True
    experiment_tag: str = "sflv1_toniot_iid_5000"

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


# Default configuration
SFL_TONIOT_CONFIG = SplitFedTONIoTConfig()

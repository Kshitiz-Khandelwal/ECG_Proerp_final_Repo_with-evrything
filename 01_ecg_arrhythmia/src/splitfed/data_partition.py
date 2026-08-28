"""
data_partition.py
-----------------
Partitions the ECG (or TON-IoT) dataset across simulated federated clients.

Three strategies are supported:

  IID (Independent and Identically Distributed)
    Each client receives a random subset with approximately the same class
    proportions as the full dataset. Used when simulating idealised scenarios.

  Non-IID label-skewed
    Each client is assigned a dominant class. This simulates real-world
    heterogeneity where e.g. one hospital ICU sees mostly Arrhythmia patients
    while a routine screening clinic sees mostly Normal patients.

  Non-IID Dirichlet [NEW — Improved Plan §1.3]
    Samples per-client class proportions from a Dirichlet(alpha) distribution.
    alpha=0.5 is the standard in 2024-2025 SplitFed literature; alpha=0.1 is
    extreme Non-IID. Results are directly comparable across papers.
    Reference: Hsieh et al. 2020 (Quagmire); standard in SCAFFOLD, FedProx evals.

Returns
-------
  A list of ClientShard NamedTuples, one per client.
  Indices refer to positions in the passed-in records list.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import NamedTuple

import numpy as np


class ClientShard(NamedTuple):
    client_id: int
    train_indices: list[int]   # into the global records list
    test_indices: list[int]
    train_label_counts: dict[int, int]
    test_label_counts: dict[int, int]
    n_train: int
    n_test: int


def _count_labels(indices: list[int], labels: list[int]) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for idx in indices:
        counts[labels[idx]] += 1
    return dict(counts)


def partition_iid(
    records: list,
    num_clients: int,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> list[ClientShard]:
    """
    IID stratified partition.

    Splits each class group equally among clients, then assigns test_fraction
    of each client's shard as its local test split.

    Parameters
    ----------
    records : list[ECGRecord]
        Full dataset ordered list.
    num_clients : int
        Number of simulated clients.
    test_fraction : float
        Fraction of each client shard to hold out for local evaluation.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list[ClientShard]
    """
    rng = random.Random(seed)

    labels = [r.label for r in records]
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        label_to_indices[lbl].append(idx)

    # Shuffle within each class
    for lbl in label_to_indices:
        rng.shuffle(label_to_indices[lbl])

    # Assign indices to clients round-robin per class (ensures IID balance)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]
    for lbl, idxs in label_to_indices.items():
        for i, idx in enumerate(idxs):
            client_indices[i % num_clients].append(idx)

    shards: list[ClientShard] = []
    for cid in range(num_clients):
        all_idx = client_indices[cid]
        rng.shuffle(all_idx)
        split = max(1, int(len(all_idx) * (1 - test_fraction)))
        train_idx = all_idx[:split]
        test_idx = all_idx[split:]
        shards.append(
            ClientShard(
                client_id=cid,
                train_indices=train_idx,
                test_indices=test_idx,
                train_label_counts=_count_labels(train_idx, labels),
                test_label_counts=_count_labels(test_idx, labels),
                n_train=len(train_idx),
                n_test=len(test_idx),
            )
        )
    return shards


def partition_noniid(
    records: list,
    num_clients: int,
    dominant_class_per_client: list[int] | None = None,
    dominant_fraction: float = 0.70,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> list[ClientShard]:
    """
    Non-IID label-skewed partition.

    Each client is given `dominant_fraction` of its records from a single
    dominant class, with the remainder drawn uniformly from other classes.

    Parameters
    ----------
    records : list[ECGRecord]
    num_clients : int
    dominant_class_per_client : list[int] | None
        Which class each client dominates.  If None, cycles through [0,1,2].
        Length must equal num_clients if provided.
    dominant_fraction : float
        Fraction of each client's shard that comes from the dominant class.
    test_fraction : float
    seed : int

    Returns
    -------
    list[ClientShard]
    """
    rng = random.Random(seed)

    labels = [r.label for r in records]
    unique_classes = sorted(set(labels))
    n_classes = len(unique_classes)

    if dominant_class_per_client is None:
        dominant_class_per_client = [i % n_classes for i in range(num_clients)]
    if len(dominant_class_per_client) != num_clients:
        raise ValueError(
            "dominant_class_per_client must have length == num_clients."
        )

    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        label_to_indices[lbl].append(idx)
    for lbl in label_to_indices:
        rng.shuffle(label_to_indices[lbl])

    # Each client gets shard_size items total
    n_total = len(records)
    shard_size = n_total // num_clients

    # Pointers per class pool (we consume greedily)
    class_ptr: dict[int, int] = {lbl: 0 for lbl in unique_classes}

    shards: list[ClientShard] = []
    for cid in range(num_clients):
        dom_cls = dominant_class_per_client[cid]
        n_dominant = int(shard_size * dominant_fraction)
        n_other = shard_size - n_dominant

        client_idx: list[int] = []

        # Take from dominant class
        dom_pool = label_to_indices[dom_cls]
        start = class_ptr[dom_cls]
        take = min(n_dominant, len(dom_pool) - start)
        client_idx.extend(dom_pool[start : start + take])
        class_ptr[dom_cls] = start + take

        # Fill remainder from other classes equally
        other_classes = [c for c in unique_classes if c != dom_cls]
        per_other = max(1, n_other // max(1, len(other_classes)))
        for other_cls in other_classes:
            pool = label_to_indices[other_cls]
            s = class_ptr[other_cls]
            t = min(per_other, len(pool) - s)
            client_idx.extend(pool[s : s + t])
            class_ptr[other_cls] = s + t

        rng.shuffle(client_idx)
        split = max(1, int(len(client_idx) * (1 - test_fraction)))
        train_idx = client_idx[:split]
        test_idx = client_idx[split:]

        shards.append(
            ClientShard(
                client_id=cid,
                train_indices=train_idx,
                test_indices=test_idx,
                train_label_counts=_count_labels(train_idx, labels),
                test_label_counts=_count_labels(test_idx, labels),
                n_train=len(train_idx),
                n_test=len(test_idx),
            )
        )
    return shards


def partition_noniid_dirichlet(
    records: list,
    num_clients: int,
    alpha: float = 0.5,
    test_fraction: float = 0.20,
    min_shard_size: int = 10,
    seed: int = 42,
    max_retries: int = 100,
) -> list["ClientShard"]:
    """
    Non-IID Dirichlet partition (Improved Plan §1.3 — standard in 2024-2025 SplitFed papers).

    Samples per-client class proportions from Dirichlet(alpha) distribution.
    Lower alpha = more skewed distribution = stronger Non-IID.

      alpha = 100  ~ IID (very balanced)
      alpha = 0.5  ~ moderately Non-IID  (STANDARD for FL literature comparison)
      alpha = 0.1  ~ extreme Non-IID     (worst-case scenario)

    Parameters
    ----------
    records : list[ECGRecord] or similar
        Full dataset. Each record must have a `.label` attribute.
    num_clients : int
        Number of simulated federated clients.
    alpha : float
        Dirichlet concentration parameter. Default 0.5.
    test_fraction : float
        Fraction of each client shard held out for local test evaluation.
    min_shard_size : int
        Minimum acceptable shard size per client. Retries sampling if violated.
    seed : int
        Random seed for reproducibility.
    max_retries : int
        Maximum number of Dirichlet re-sampling attempts before raising.

    Returns
    -------
    list[ClientShard]

    References
    ----------
    Hsieh et al. 2020 — Quagmire paper (Non-IID benchmarking)
    Li et al. 2020 — FedProx paper (uses Dirichlet 0.5 throughout)
    """
    rng = np.random.default_rng(seed)

    labels = np.array([r.label for r in records])
    unique_classes = np.unique(labels)
    n_classes = len(unique_classes)

    idx_batch: list[list[int]] = [[] for _ in range(num_clients)]

    for attempt in range(max_retries):
        idx_batch = [[] for _ in range(num_clients)]

        for k in unique_classes:
            idx_k = np.where(labels == k)[0].tolist()
            rng.shuffle(idx_k)

            # Sample proportions from Dirichlet and convert to split points
            proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
            cum_props = np.cumsum(proportions)
            split_points = (cum_props * len(idx_k)).astype(int)[:-1]

            splits = np.split(idx_k, split_points)
            for i, chunk in enumerate(splits):
                idx_batch[i].extend(chunk.tolist())

        min_size = min(len(b) for b in idx_batch)
        if min_size >= min_shard_size:
            break
    else:
        raise RuntimeError(
            f"Dirichlet partition failed to produce shards of size >= {min_shard_size} "
            f"after {max_retries} attempts. Try increasing alpha or min_shard_size."
        )

    py_rng = random.Random(seed)
    labels_list = labels.tolist()
    shards: list[ClientShard] = []

    for cid, client_idx in enumerate(idx_batch):
        py_rng.shuffle(client_idx)
        split = max(1, int(len(client_idx) * (1 - test_fraction)))
        train_idx = client_idx[:split]
        test_idx  = client_idx[split:]
        shards.append(
            ClientShard(
                client_id=cid,
                train_indices=train_idx,
                test_indices=test_idx,
                train_label_counts=_count_labels(train_idx, labels_list),
                test_label_counts=_count_labels(test_idx, labels_list),
                n_train=len(train_idx),
                n_test=len(test_idx),
            )
        )
    return shards


def print_shard_summary(shards: list[ClientShard], label_names: dict[int, str] | None = None) -> None:
    """Print a quick summary of shard sizes and class distributions."""
    label_names = label_names or {}
    print(f"{'Client':<8} {'N-Train':<10} {'N-Test':<10} {'Train label distribution'}")
    print("-" * 72)
    for s in shards:
        dist_parts = []
        for lbl, cnt in sorted(s.train_label_counts.items()):
            name = label_names.get(lbl, str(lbl))
            dist_parts.append(f"{name}={cnt}")
        print(f"  {s.client_id:<6} {s.n_train:<10} {s.n_test:<10} {', '.join(dist_parts)}")


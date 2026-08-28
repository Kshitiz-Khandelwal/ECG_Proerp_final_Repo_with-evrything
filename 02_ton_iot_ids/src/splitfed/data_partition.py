"""
data_partition.py
-----------------
Partitions the TON-IoT dataset indices across simulated federated clients.
Supports IID, Non-IID label-skewed, and Dirichlet Non-IID.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import NamedTuple
import numpy as np


class ClientShard(NamedTuple):
    client_id: int
    train_indices: list[int]
    test_indices: list[int]
    train_label_counts: dict[int, int]
    test_label_counts: dict[int, int]
    n_train: int
    n_test: int


def _count_labels(indices: list[int], labels: np.ndarray | list[int]) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for idx in indices:
        counts[int(labels[idx])] += 1
    return dict(counts)


def partition_iid(
    labels: np.ndarray,
    num_clients: int,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> list[ClientShard]:
    """
    IID stratified partition.
    """
    rng = random.Random(seed)

    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        label_to_indices[int(lbl)].append(idx)

    # Shuffle within each class
    for lbl in label_to_indices:
        rng.shuffle(label_to_indices[lbl])

    # Assign indices to clients round-robin per class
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
    labels: np.ndarray,
    num_clients: int,
    dominant_class_per_client: list[int] | None = None,
    dominant_fraction: float = 0.70,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> list[ClientShard]:
    """
    Non-IID label-skewed partition.
    """
    rng = random.Random(seed)
    unique_classes = sorted(list(set(labels)))
    n_classes = len(unique_classes)

    if dominant_class_per_client is None:
        dominant_class_per_client = [i % n_classes for i in range(num_clients)]
    if len(dominant_class_per_client) != num_clients:
        raise ValueError("dominant_class_per_client must have length == num_clients.")

    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        label_to_indices[int(lbl)].append(idx)
    for lbl in label_to_indices:
        rng.shuffle(label_to_indices[lbl])

    shard_size = len(labels) // num_clients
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
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    test_fraction: float = 0.20,
    min_shard_size: int = 10,
    seed: int = 42,
    max_retries: int = 100,
) -> list[ClientShard]:
    """
    Non-IID Dirichlet partition.
    """
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)

    idx_batch: list[list[int]] = [[] for _ in range(num_clients)]

    for attempt in range(max_retries):
        idx_batch = [[] for _ in range(num_clients)]

        for k in unique_classes:
            idx_k = np.where(labels == k)[0].tolist()
            rng.shuffle(idx_k)

            # Sample proportions from Dirichlet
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
            f"after {max_retries} attempts. Try increasing alpha."
        )

    py_rng = random.Random(seed)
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
                train_label_counts=_count_labels(train_idx, labels),
                test_label_counts=_count_labels(test_idx, labels),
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

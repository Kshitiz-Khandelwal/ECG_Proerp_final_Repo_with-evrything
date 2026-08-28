"""
fed_avg.py
----------
Federated Averaging (FedAvg) aggregation + FedProx proximal penalty for TON-IoT.
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn


def fed_avg(weight_list: list[dict]) -> dict:
    """
    Compute the element-wise mean of a list of model state_dicts.
    """
    if not weight_list:
        raise ValueError("fed_avg: received empty weight list.")
    if len(weight_list) == 1:
        return copy.deepcopy(weight_list[0])

    averaged = copy.deepcopy(weight_list[0])
    n = len(weight_list)

    for key in averaged.keys():
        for i in range(1, n):
            averaged[key] = averaged[key] + weight_list[i][key]
        averaged[key] = torch.div(averaged[key], n)

    return averaged


def weighted_fed_avg(
    weight_list: list[dict],
    sample_counts: list[int],
) -> dict:
    """
    Weighted FedAvg — weights each client's contribution by its dataset size.
    """
    if len(weight_list) != len(sample_counts):
        raise ValueError("weight_list and sample_counts must have the same length.")

    total = sum(sample_counts)
    if total == 0:
        raise ValueError("Total sample count is zero.")

    averaged = copy.deepcopy(weight_list[0])
    for key in averaged.keys():
        averaged[key] = torch.zeros_like(averaged[key], dtype=torch.float32)

    for client_weights, count in zip(weight_list, sample_counts):
        frac = count / total
        for key in averaged.keys():
            averaged[key] = averaged[key] + client_weights[key].float() * frac

    return averaged


def fed_prox_penalty(
    net_local: nn.Module,
    net_glob: nn.Module,
    mu: float,
) -> torch.Tensor:
    """
    Compute the FedProx proximal regularisation term for the client's loss.
    """
    if mu <= 0.0:
        return torch.zeros(1, requires_grad=False)

    penalty = sum(
        (p_local - p_glob.detach()).pow(2).sum()
        for p_local, p_glob in zip(net_local.parameters(), net_glob.parameters())
    )
    return (mu / 2.0) * penalty

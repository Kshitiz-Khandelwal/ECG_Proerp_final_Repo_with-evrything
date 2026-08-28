"""
fed_avg.py
----------
Federated Averaging (FedAvg) aggregation + FedProx proximal penalty.

FedAvg
  Identical to the FedAvg() function used in the reference SplitFed paper code
  (SFLV1_ResNet_HAM10000.py). Averages a list of state_dict weight dictionaries
  element-wise across all participating clients.

FedProx (Li et al., 2020 — https://arxiv.org/abs/1812.06127)
  Adds a proximal regularisation term (mu/2)*||w_local - w_glob||² to each
  client's loss during local training to prevent local models from drifting
  too far from the global model — critical for Non-IID data.

  Usage in sfl_client.py train():
    prox = fed_prox_penalty(net_local, net_glob_client, mu=MU_FEDPROX)
    prox.backward()   # called after fx.backward(dfx), before optimizer.step()
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# 1. Uniform FedAvg (paper default)
# ──────────────────────────────────────────────────────────────────────────────

def fed_avg(weight_list: list[dict]) -> dict:
    """
    Compute the element-wise mean of a list of model state_dicts.

    Parameters
    ----------
    weight_list : list[dict]
        A list of model.state_dict() dictionaries, one per participating client.
        All dicts must have identical keys and tensor shapes.

    Returns
    -------
    averaged_weights : dict
        A new state_dict with each parameter tensor replaced by the mean
        across all client contributions.

    Notes
    -----
    Direct port of FedAvg() from SFLV1_ResNet_HAM10000.py (Thapa et al. 2020).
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


# ──────────────────────────────────────────────────────────────────────────────
# 2. Weighted FedAvg (for unequal shard sizes)
# ──────────────────────────────────────────────────────────────────────────────

def weighted_fed_avg(
    weight_list: list[dict],
    sample_counts: list[int],
) -> dict:
    """
    Weighted FedAvg — weights each client's contribution by its dataset size.

    Preferable to uniform averaging when client shards are unequal in size
    (non-IID or unbalanced partitions).

    Parameters
    ----------
    weight_list : list[dict]
        One state_dict per client.
    sample_counts : list[int]
        Number of training samples for each client (same ordering as weight_list).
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


# ──────────────────────────────────────────────────────────────────────────────
# 3. FedProx proximal penalty
# ──────────────────────────────────────────────────────────────────────────────

def fed_prox_penalty(
    net_local: nn.Module,
    net_glob: nn.Module,
    mu: float,
) -> torch.Tensor:
    """
    Compute the FedProx proximal regularisation term for the client's loss.

    FedProx adds (mu/2) * ||w_local - w_global||² to the client's total loss
    during local training. This keeps local models close to the global model,
    preventing gradient divergence on Non-IID data.

    Reference
    ---------
    Li et al., 2020 — "Federated Optimization in Heterogeneous Networks"
    (ICLR 2020), https://arxiv.org/abs/1812.06127

    Parameters
    ----------
    net_local : nn.Module
        The local client model (currently being trained, parameters active).
    net_glob : nn.Module
        A frozen snapshot of the global client model at the start of this round.
        Typically `copy.deepcopy(net_glob_client)` captured before training.
        Must be on the same device as net_local.
    mu : float
        Proximal term coefficient. Recommended sweep: 0.001, 0.01, 0.1.
        mu=0 → reduces to pure FedAvg (no regularisation).
        mu=0.01 is the safe default from the FedProx paper.

    Returns
    -------
    prox_loss : torch.Tensor (scalar, requires_grad=True)
        The proximal penalty. Call .backward() on this after fx.backward(dfx)
        and before optimizer.step() in the client's train loop.

    Example
    -------
    # Inside ECGSFLClient.train():
    from splitfed.fed_avg import fed_prox_penalty

    fx = net_local(images)
    client_fx = fx.clone().detach().requires_grad_(True)
    dfx = train_server(client_fx, handcrafted, labels, ...)
    fx.backward(dfx)

    if mu > 0:
        prox = fed_prox_penalty(net_local, net_glob_client_frozen, mu)
        prox.backward()

    optimizer.step()
    """
    if mu <= 0.0:
        # Return a zero tensor that won't affect backward — avoids branch overhead
        return torch.zeros(1, requires_grad=False)

    penalty = sum(
        (p_local - p_glob.detach()).pow(2).sum()
        for p_local, p_glob in zip(net_local.parameters(), net_glob.parameters())
    )
    return (mu / 2.0) * penalty

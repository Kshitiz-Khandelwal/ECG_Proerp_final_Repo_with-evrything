"""
sfl_server.py
-------------
Server-side functions for TON-IoT SplitFed training and evaluation.
Identical structure to healthcare SFL server but tailored for tabular data (no handcrafted feature fusion).
"""
from __future__ import annotations

import copy
from typing import Callable

import torch
import torch.nn as nn

from splitfed.fed_avg import fed_avg


# Global server-side state
_STATE: dict = {}


def reset_server_state(
    net_glob_server: nn.Module,
    num_clients: int,
    sfl_version: str = "v1",
) -> None:
    """
    Initialise (or re-initialise) all server-side global state.
    """
    global _STATE
    _STATE = {
        "sfl_version": sfl_version,
        "num_clients": num_clients,
        "net_glob_server": net_glob_server,
        # SFLv1: maintain one server copy per client
        "net_model_server": [copy.deepcopy(net_glob_server) for _ in range(num_clients)],
        # Accumulators per batch
        "batch_loss_train": [],
        "batch_acc_train": [],
        "batch_loss_test": [],
        "batch_acc_test": [],
        # Accumulators per local epoch (one user)
        "loss_train_collect_user": [],
        "acc_train_collect_user": [],
        "loss_test_collect_user": [],
        "acc_test_collect_user": [],
        # Accumulators per global round (all users)
        "loss_train_collect": [],
        "acc_train_collect": [],
        "loss_test_collect": [],
        "acc_test_collect": [],
        # Server weight list for FedAvg (SFLv1)
        "w_locals_server": [],
        # Which client idx have completed their local epoch in this round
        "idx_collect": [],
        # Flags
        "l_epoch_check": False,
        "fed_check": False,
        # Running averages for console display
        "acc_avg_all_user_train": 0.0,
        "loss_avg_all_user_train": 0.0,
        # Batch count (within one client's epoch)
        "count1": 0,
        "count2": 0,
        # Server net used per batch (SFLv1 uses net_model_server[idx])
        "net_server": copy.deepcopy(net_glob_server),
    }


def _calculate_accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    return 100.0 * correct.float().item() / preds.shape[0]


def train_server(
    fx_client: torch.Tensor,
    y: torch.Tensor,
    l_epoch_count: int,
    l_epoch: int,
    idx: int,
    len_batch: int,
    device: str,
    criterion: nn.Module,
    lr: float,
    log_fn: Callable[[str], None] | None = None,
) -> torch.Tensor:
    """
    SERVER-SIDE training step (called once per batch, per client).
    """
    s = _STATE
    sfl_version = s["sfl_version"]

    # Select which server model to use
    if sfl_version == "v1":
        net_server = copy.deepcopy(s["net_model_server"][idx]).to(device)
    else:
        # v2: single shared model
        net_server = s["net_glob_server"]

    net_server.train()
    optimizer_server = torch.optim.Adam(net_server.parameters(), lr=lr)
    optimizer_server.zero_grad()

    fx_client = fx_client.to(device)
    y = y.to(device)

    # Forward pass (server side)
    logits = net_server(fx_client)
    loss = criterion(logits, y)
    acc = _calculate_accuracy(logits, y)

    # Backward pass
    loss.backward()
    # The gradient of the loss w.r.t. fx_client is what the client needs
    dfx_client = fx_client.grad.clone().detach()
    optimizer_server.step()

    s["batch_loss_train"].append(loss.item())
    s["batch_acc_train"].append(acc)

    # Update the server model copy for SFLv1
    if sfl_version == "v1":
        s["net_model_server"][idx] = copy.deepcopy(net_server)

    # Track end-of-epoch aggregation
    s["count1"] += 1
    if s["count1"] == len_batch:
        acc_avg = sum(s["batch_acc_train"]) / len(s["batch_acc_train"])
        loss_avg = sum(s["batch_loss_train"]) / len(s["batch_loss_train"])
        s["batch_acc_train"] = []
        s["batch_loss_train"] = []
        s["count1"] = 0

        if log_fn:
            log_fn(
                f"  [Server] Client{idx} Train | Epoch {l_epoch_count} | "
                f"Acc={acc_avg:.2f}% Loss={loss_avg:.4f}"
            )

        if l_epoch_count == l_epoch - 1:
            # One full local epoch finished for this client
            s["l_epoch_check"] = True
            s["loss_train_collect_user"].append(loss_avg)
            s["acc_train_collect_user"].append(acc_avg)

            if idx not in s["idx_collect"]:
                s["idx_collect"].append(idx)

            if sfl_version == "v1":
                # Store this client's server weights for later FedAvg
                s["w_locals_server"].append(copy.deepcopy(net_server.state_dict()))

        # Federation: all clients served this round
        if len(s["idx_collect"]) == s["num_clients"]:
            s["fed_check"] = True

            if sfl_version == "v1":
                # FedAvg on server-side weights
                w_glob_server = fed_avg(s["w_locals_server"])
                s["net_glob_server"].load_state_dict(w_glob_server)
                s["net_model_server"] = [
                    copy.deepcopy(s["net_glob_server"])
                    for _ in range(s["num_clients"])
                ]
                s["w_locals_server"] = []

            s["acc_avg_all_user_train"] = (
                sum(s["acc_train_collect_user"]) / len(s["acc_train_collect_user"])
            )
            s["loss_avg_all_user_train"] = (
                sum(s["loss_train_collect_user"]) / len(s["loss_train_collect_user"])
            )
            s["loss_train_collect"].append(s["loss_avg_all_user_train"])
            s["acc_train_collect"].append(s["acc_avg_all_user_train"])

            s["idx_collect"] = []
            s["acc_train_collect_user"] = []
            s["loss_train_collect_user"] = []

    return dfx_client


def evaluate_server(
    fx_client: torch.Tensor,
    y: torch.Tensor,
    idx: int,
    len_batch: int,
    ell: int,
    device: str,
    criterion: nn.Module,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """
    SERVER-SIDE evaluation step (called once per test batch, per client).
    """
    s = _STATE
    sfl_version = s["sfl_version"]

    if sfl_version == "v1":
        net = copy.deepcopy(s["net_model_server"][idx]).to(device)
    else:
        net = s["net_glob_server"]

    net.eval()

    with torch.no_grad():
        fx_client = fx_client.to(device)
        y = y.to(device)

        logits = net(fx_client)
        loss = criterion(logits, y)
        acc = _calculate_accuracy(logits, y)

    s["batch_loss_test"].append(loss.item())
    s["batch_acc_test"].append(acc)

    s["count2"] += 1
    if s["count2"] == len_batch:
        acc_avg = sum(s["batch_acc_test"]) / len(s["batch_acc_test"])
        loss_avg = sum(s["batch_loss_test"]) / len(s["batch_loss_test"])
        s["batch_acc_test"] = []
        s["batch_loss_test"] = []
        s["count2"] = 0

        if log_fn:
            log_fn(
                f"  [Server] Client{idx} Test  | Acc={acc_avg:.2f}% Loss={loss_avg:.4f}"
            )

        if s["l_epoch_check"]:
            s["l_epoch_check"] = False
            s["loss_test_collect_user"].append(loss_avg)
            s["acc_test_collect_user"].append(acc_avg)

        if s["fed_check"]:
            s["fed_check"] = False
            acc_avg_all = sum(s["acc_test_collect_user"]) / len(s["acc_test_collect_user"])
            loss_avg_all = sum(s["loss_test_collect_user"]) / len(s["loss_test_collect_user"])

            s["loss_test_collect"].append(loss_avg_all)
            s["acc_test_collect"].append(acc_avg_all)
            s["acc_test_collect_user"] = []
            s["loss_test_collect_user"] = []

            print("=" * 58)
            print(f" SFLv{sfl_version[-1]} SERVER | Round {ell:3d}")
            print(
                f"  Train — Avg Acc: {s['acc_avg_all_user_train']:.2f}%  "
                f"Avg Loss: {s['loss_avg_all_user_train']:.4f}"
            )
            print(
                f"  Test  — Avg Acc: {acc_avg_all:.2f}%  "
                f"Avg Loss: {loss_avg_all:.4f}"
            )
            print("=" * 58)


def get_round_metrics() -> dict:
    """
    Return the collected training and test metrics across all rounds.
    """
    s = _STATE
    return {
        "acc_train": list(s["acc_train_collect"]),
        "loss_train": list(s["loss_train_collect"]),
        "acc_test": list(s["acc_test_collect"]),
        "loss_test": list(s["loss_test_collect"]),
    }


def get_global_server_model() -> nn.Module:
    """Return the current global server model after federation."""
    return _STATE["net_glob_server"]

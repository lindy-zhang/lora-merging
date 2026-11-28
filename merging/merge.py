"""Ways to combine task vectors tau_1..tau_T into a single delta, with no further training.

All functions take a list of task vectors ({layer name: tensor}) and return one.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

Delta = dict[str, torch.Tensor]


def merge_average(taus: list[Delta]) -> Delta:
    """(1/T) * sum_i tau_i. No hyperparameters. Each task's unique updates shrink by a factor of T."""
    return {name: sum(t[name] for t in taus) / len(taus) for name in taus[0]}


def merge_task_arithmetic(taus: list[Delta], lam: float) -> Delta:
    """lam * sum_i tau_i (Ilharco et al., 2023). lam = 1/T is averaging; lam = 1 applies every update in full."""
    return {name: lam * sum(t[name] for t in taus) for name in taus[0]}


def merge_ties(taus: list[Delta], lam: float, density: float = 0.2) -> Delta:
    """TIES-merging (Yadav et al., 2023), applied separately to each weight matrix:

    1. Trim:         keep each task's top `density` fraction of entries by magnitude, zero the rest.
    2. Elect sign:   per entry, the sign of the sum of trimmed values (a magnitude-weighted vote).
    3. Disjoint mean: average only the entries that agree with the elected sign, then scale by lam.
    """
    merged = {}
    for name in taus[0]:
        X = torch.stack([t[name].flatten() for t in taus])              # (T, P)
        k = max(1, int((1 - density) * X.shape[1]))
        threshold = X.abs().kthvalue(k, dim=1, keepdim=True).values      # per-task cutoff
        X = X * (X.abs() >= threshold)                                   # 1. trim
        sign = torch.sign(X.sum(0))                                      # 2. elect sign
        agree = (torch.sign(X) == sign) & (X != 0)
        mean = (X * agree).sum(0) / agree.sum(0).clamp(min=1)            # 3. disjoint mean
        merged[name] = lam * mean.reshape(taus[0][name].shape)
    return merged


def tune_lambda(merge_fn: Callable[[list[Delta], float], Delta], taus: list[Delta],
                score_fn: Callable[[Delta], dict[str, float]], grid) -> tuple[float, dict]:
    """Pick lam by the mean of score_fn(merged delta) over a grid.

    score_fn should evaluate on VALIDATION data. Returns (best lam, {lam: per-task scores}).
    """
    curve = {lam: score_fn(merge_fn(taus, lam)) for lam in grid}
    best = max(grid, key=lambda lam: np.mean(list(curve[lam].values())))
    return best, curve

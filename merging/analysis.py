"""Task-vector geometry, result tables, and plots."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

Delta = dict[str, torch.Tensor]


def flatten(tau: Delta) -> torch.Tensor:
    return torch.cat([v.flatten() for v in tau.values()])


def top_mask(v: torch.Tensor, density: float = 0.2) -> torch.Tensor:
    """True for the `density` fraction of entries with the largest magnitude."""
    k = max(1, int((1 - density) * v.numel()))
    return v.abs() >= v.abs().cpu().kthvalue(k).values.to(v.device)


def cosine_matrix(vectors: dict[str, Delta]) -> pd.DataFrame:
    """Pairwise cosine similarity of flattened task vectors.
    Near 0 = the tasks change the weights in unrelated directions (little interference)."""
    flat = {n: flatten(t) for n, t in vectors.items()}
    names = list(flat)
    return pd.DataFrame([[F.cosine_similarity(flat[a], flat[b], dim=0).item() for b in names] for a in names],
                        index=names, columns=names)


def sign_conflict_matrix(vectors: dict[str, Delta], density: float = 0.2) -> pd.DataFrame:
    """Among entries in the top `density` of BOTH task vectors, the fraction with opposite signs.
    Unrelated random vectors give about 0.5; these are the entries averaging partly cancels."""
    flat = {n: flatten(t) for n, t in vectors.items()}
    masks = {n: top_mask(v, density) for n, v in flat.items()}
    names = list(flat)
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            both = masks[a] & masks[b]
            disagree = (torch.sign(flat[a]) != torch.sign(flat[b])) & both
            out.loc[a, b] = disagree.sum().item() / max(both.sum().item(), 1)
    return out


def results_table(results: dict[str, dict[str, float]], expert: dict[str, float], tasks) -> pd.DataFrame:
    """Rows = methods, columns = per-task accuracy, mean, and accuracy normalized by the experts.
    'normalized' = mean over tasks of (method acc / expert acc); 1.0 means matching every expert."""
    df = pd.DataFrame(results).T[list(tasks)]
    df["mean"] = df.mean(axis=1)
    df["normalized"] = (df[list(tasks)] / pd.Series(expert)[list(tasks)]).mean(axis=1)
    return df


def plot_matrix(df: pd.DataFrame, title: str, vmin=0.0, vmax=1.0, cmap="Blues", xlabel=None, ylabel=None):
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 2.5, 0.6 * df.shape[0] + 1.5))
    im = ax.imshow(df.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=20)
    ax.set_yticks(range(df.shape[0]), df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, f"{df.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im)
    fig.tight_layout()
    return fig


def plot_lambda_curves(curves: dict[str, dict[float, dict[str, float]]], tasks):
    """One panel per merge method: validation accuracy of each task (and the mean) vs. lambda."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.6), sharey=True, squeeze=False)
    for ax, (method, curve) in zip(axes[0], curves.items()):
        grid = list(curve)
        for t in tasks:
            ax.plot(grid, [curve[lam][t] for lam in grid], marker="o", label=t)
        ax.plot(grid, [np.mean([curve[lam][t] for t in tasks]) for lam in grid], "k--", lw=2, label="mean")
        ax.set(xlabel="λ", title=f"{method}: validation accuracy vs. λ")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_results(df: pd.DataFrame, tasks):
    ax = df[list(tasks)].plot.bar(figsize=(10, 3.8), rot=20, width=0.8)
    ax.set(ylabel="test accuracy", ylim=(0, 1), title="Per-task accuracy by method")
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()
    return ax.figure

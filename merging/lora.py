"""LoRA from scratch, plus the helpers that turn a fine-tune into a task vector.

LoRA freezes a pretrained linear layer W0 and learns a low-rank update:

    h = W0 x + (alpha / r) * B A x,    A: (r, d_in),  B: (d_out, r),  r << d_in, d_out

The weight change it represents is  delta_W = (alpha / r) * B @ A,  a dense (d_out, d_in)
matrix of rank at most r. Collected across all adapted layers, those matrices form the
task vector. Everything in this project (experts, merges, the base model) is evaluated
as W0 + some delta.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear and adds a trainable low-rank update."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.lora_on = True   # False = ignore A and B (used when evaluating W0 + delta directly)

        # Untouched copy of the pretrained weight. set_delta() overwrites base.weight with
        # W0 + delta, so W0 is needed to restore it. A buffer follows .to(device) but isn't trained.
        self.register_buffer("W0", base.weight.detach().clone(), persistent=False)

        device = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=device))   # down-projection
        self.B = nn.Parameter(torch.empty(base.out_features, r, device=device))  # up-projection
        self.reset()

    def reset(self):
        """B = 0 so B @ A = 0: training starts exactly at the pretrained model.
        A must be random. dL/dA is multiplied by B (so it is 0 while B = 0), and dL/dB is
        multiplied by A x. If A were also 0, both gradients would be 0 forever."""
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # same init nn.Linear uses
        nn.init.zeros_(self.B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.lora_on:
            # Go through the r-dimensional bottleneck: two thin matmuls instead of one
            # d_out x d_in matrix. Cast A and B to x's dtype for mixed precision.
            y = y + (x @ self.A.to(x.dtype).T) @ self.B.to(x.dtype).T * self.scale
        return y

    def delta(self) -> torch.Tensor:
        """The dense weight change this adapter represents (detached, float32)."""
        return (self.scale * self.B @ self.A).detach().float()


def add_lora(model: nn.Module, targets, r: int, alpha: float) -> dict[str, LoRALinear]:
    """Replace every nn.Linear whose attribute name is in `targets` with a LoRALinear.

    Returns {full module name: LoRALinear}, e.g. "model.layers.0.self_attn.q_proj".
    """
    for p in model.parameters():
        p.requires_grad_(False)          # freeze everything; only A and B will train
    loras = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r, alpha)
                setattr(module, child_name, wrapped)
                loras[f"{name}.{child_name}" if name else child_name] = wrapped
    return loras


def lora_parameters(loras: dict[str, LoRALinear]) -> list[nn.Parameter]:
    return [p for layer in loras.values() for p in (layer.A, layer.B)]


def task_vector(loras: dict[str, LoRALinear]) -> dict[str, torch.Tensor]:
    """Snapshot of the current fine-tune as {layer name: delta_W}."""
    return {name: layer.delta() for name, layer in loras.items()}


def zero_delta(loras: dict[str, LoRALinear]) -> dict[str, torch.Tensor]:
    """The task vector of the base model (no change anywhere)."""
    return {name: torch.zeros_like(layer.W0, dtype=torch.float32) for name, layer in loras.items()}


def set_delta(loras: dict[str, LoRALinear], delta: dict[str, torch.Tensor] | None = None):
    """Put the model into one of two modes.

    delta is None  -> training mode: base weights are the original W0 and the LoRA path is on.
    delta is given -> evaluation mode: base weights become W0 + delta[name] and the LoRA
                      path is off, so the model computes exactly with W0 + delta.
    """
    for name, layer in loras.items():
        w = layer.W0 if delta is None else layer.W0 + delta[name].to(layer.W0.device, layer.W0.dtype)
        layer.base.weight.data.copy_(w)
        layer.lora_on = delta is None

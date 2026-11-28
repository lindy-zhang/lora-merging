"""All experiment settings in one place.

`Config()` is the real run. `Config.smoke_test()` is a tiny run on fake data with a small
random model; it finishes in seconds on a laptop CPU and needs no downloads.
`Config.dev()` is the real model and data at reduced size, for iterating on Colab.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    model: str = "Qwen/Qwen2.5-0.5B"
    seed: int = 0

    # data
    n_train: int = 4000   # training examples per task
    n_val: int = 200      # held out from train; used ONLY to tune merge coefficients
    n_test: int = 800     # test examples per task
    max_len: int = 160    # prompts are truncated from the left so "Answer:" is always kept

    # fine-tuning
    steps: int = 500      # optimizer steps per task (multitask runs get steps * number of tasks)
    batch_size: int = 16
    lr: float = 2e-4
    eval_batch_size: int = 64

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    smoke: bool = False             # True = tiny random model + fake data
    cache_dir: str | None = None    # where trained task vectors are saved (e.g. a Drive folder)

    @classmethod
    def smoke_test(cls, **overrides):
        settings = dict(smoke=True, n_train=600, n_val=60, n_test=120, steps=150, lr=3e-3)
        settings.update(overrides)
        return cls(**settings)

    @classmethod
    def dev(cls, **overrides):
        settings = dict(n_train=2000, n_test=300, steps=200)
        settings.update(overrides)
        return cls(**settings)

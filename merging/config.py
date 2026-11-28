"""All experiment settings in one place.

Use `Config()` for the real run and `Config.smoke_test()` for a tiny run on fake data
that finishes in about a minute on a laptop CPU (no downloads needed).
"""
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
    steps: int = 500      # optimizer steps per single-task fine-tune
    batch_size: int = 16
    lr: float = 2e-4

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    smoke: bool = False   # True = tiny random model + fake data

    @classmethod
    def smoke_test(cls, **overrides):
        settings = dict(smoke=True, n_train=600, n_val=60, n_test=120, steps=150, lr=3e-3)
        settings.update(overrides)
        return cls(**settings)

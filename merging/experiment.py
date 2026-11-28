"""Model loading, fine-tuning, evaluation, and caching, wrapped in one Experiment object.

    exp = Experiment(Config())
    tau = exp.train(["sst2"])          # fine-tune a fresh LoRA, get its task vector
    exp.evaluate(tau, "sst2")          # accuracy of W0 + tau on SST-2
    exp.evaluate(exp.zero, "sst2")     # accuracy of the base model
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import MAIN, TASKS, Task, build_data
from .lora import add_lora, lora_parameters, set_delta, task_vector, zero_delta

Delta = dict[str, torch.Tensor]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_model(cfg: Config, data):
    if cfg.smoke:
        # Tiny randomly initialized Qwen2 with a word-level tokenizer built from the fake data.
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        pre = pre_tokenizers.Whitespace()
        words = {w for t in data for split in data[t].values() for p, _ in split for w, _ in pre.pre_tokenize_str(p)}
        words |= {label.strip() for task in TASKS.values() for label in task.labels}
        vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]"] + sorted(words))}
        tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tk.pre_tokenizer = pre
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]")
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.model)
        # float32 on purpose: merged weights W0 + delta are stored here, and small task-vector
        # entries would be partly rounded away if W0 were stored in float16. Mixed precision
        # is still used for the matmuls (see Experiment.logits).
        model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"       # so the last position of every row is the real last token
    tok.truncation_side = "left"    # so long prompts lose their beginning, never "Answer:"
    return tok, model


class Experiment:
    def __init__(self, cfg: Config, device: str | None = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # bfloat16 on Ampere or newer (A100, L4); float16 on a T4 (no fast bfloat16 there).
        self.use_amp = self.device == "cuda"
        self.amp_dtype = (torch.bfloat16 if self.use_amp and torch.cuda.get_device_capability()[0] >= 8
                          else torch.float16)
        seed_all(cfg.seed)
        self.data = build_data(cfg)
        self.tok, model = _load_model(cfg, self.data)
        self.model = model.to(self.device).eval()
        self.loras = add_lora(self.model, cfg.targets, cfg.lora_r, cfg.lora_alpha)
        self.label_ids = {name: self._label_ids(task) for name, task in TASKS.items()}
        self.zero = zero_delta(self.loras)   # task vector of the base model

    def _label_ids(self, task: Task) -> torch.Tensor:
        ids = [self.tok(word, add_special_tokens=False).input_ids[0] for word in task.labels]
        assert len(set(ids)) == len(ids), f"label words {task.labels} share a first token"
        return torch.tensor(ids, device=self.device)

    def n_params(self) -> tuple[int, int]:
        """(trainable LoRA parameters, total parameters)."""
        lora = sum(p.numel() for p in lora_parameters(self.loras))
        lora_ids = {id(p) for p in lora_parameters(self.loras)}
        total = sum(p.numel() for p in self.model.parameters() if id(p) not in lora_ids)
        return lora, total

    # ------------------------------------------------------------------ forward pass
    def logits(self, prompts: list[str]) -> torch.Tensor:
        """Next-token logits at the end of each prompt: shape (batch, vocab)."""
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.cfg.max_len).to(self.device)
        # With left padding, real tokens don't start at position 0. Count positions over
        # real tokens only so every prompt gets the same position ids it would get alone.
        positions = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            hidden = self.model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                                      position_ids=positions).last_hidden_state
            # Only the last position matters, so apply the (big) vocab projection there only.
            return self.model.lm_head(hidden[:, -1]).float()

    # ------------------------------------------------------------------ training
    def train(self, tasks, steps: int | None = None, reset: bool = True, seed: int | None = None,
              log_every: int | None = None) -> Delta:
        """Fine-tune the LoRA on a uniform mix of `tasks` and return the task vector.

        One task = an expert. Several tasks = multitask training (each batch mixes them).
        reset=False continues from the current adapter (used for sequential fine-tuning).
        """
        cfg = self.cfg
        steps = steps or cfg.steps * len(tasks)
        seed = cfg.seed if seed is None else seed
        seed_all(seed)
        set_delta(self.loras, None)                          # W0 + LoRA path
        if reset:
            for layer in self.loras.values():
                layer.reset()

        params = lora_parameters(self.loras)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        warmup = min(30, steps // 10 + 1)                    # linear warmup, then cosine decay
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / steps)))
        # Loss scaling keeps small float16 gradients from underflowing to zero.
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)

        pool = [(t, ex) for t in tasks for ex in self.data[t]["train"]]
        rng = random.Random(seed)
        self.model.train()
        for step in range(steps):
            batch = rng.sample(pool, cfg.batch_size)
            logits = self.logits([prompt for _, (prompt, _) in batch])
            targets = torch.stack([self.label_ids[t][y] for t, (_, y) in batch])
            # Ordinary next-token cross-entropy over the full vocabulary: the correct answer
            # word should be the most likely next token after "Answer:".
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("loss became NaN/inf; try a lower learning rate")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if log_every and (step % log_every == 0 or step == steps - 1):
                print(f"  step {step:5d}  loss {loss.item():.3f}")
        self.model.eval()
        for p in params:
            p.requires_grad_(False)
        return task_vector(self.loras)

    def train_sequential(self, tasks, seed: int | None = None) -> list[Delta]:
        """Fine-tune one adapter on tasks[0], then tasks[1], ... Returns the task vector after each stage."""
        seed = self.cfg.seed if seed is None else seed
        return [self.train([t], reset=(k == 0), seed=seed + k) for k, t in enumerate(tasks)]

    # ------------------------------------------------------------------ caching
    def cached(self, name: str, fn, **key):
        """Return fn()'s result, saving it to cfg.cache_dir and loading it on later calls.

        The file name includes a hash of the whole config plus `key`, so changing any
        setting retrains instead of silently reusing a stale result.
        """
        if not self.cfg.cache_dir:
            return fn()
        settings = {k: v for k, v in asdict(self.cfg).items() if k != "cache_dir"}
        digest = hashlib.md5(json.dumps([settings, key], sort_keys=True, default=str).encode()).hexdigest()[:10]
        path = os.path.join(self.cfg.cache_dir, f"{name}-{digest}.pt")
        if os.path.exists(path):
            return torch.load(path, map_location=self.device)
        result = fn()
        os.makedirs(self.cfg.cache_dir, exist_ok=True)
        torch.save(result, path)
        return result

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, delta: Delta, task: str, split: str = "test") -> float:
        """Accuracy of W0 + delta on one task, choosing among that task's label words only."""
        set_delta(self.loras, delta)
        examples = self.data[task][split]
        correct = 0
        for i in range(0, len(examples), self.cfg.eval_batch_size):
            batch = examples[i:i + self.cfg.eval_batch_size]
            scores = self.logits([p for p, _ in batch])[:, self.label_ids[task]]
            correct += (scores.argmax(-1).cpu() == torch.tensor([y for _, y in batch])).sum().item()
        return correct / len(examples)

    def eval_all(self, delta: Delta, tasks=MAIN, split: str = "test") -> dict[str, float]:
        return {t: self.evaluate(delta, t, split) for t in tasks}

    @torch.no_grad()
    def check_delta_path(self, task: str, n: int = 64) -> dict[str, float]:
        """Sanity check for the adapter currently loaded: do the LoRA path and the dense
        W0 + delta path give the same predictions? They should agree (up to rounding)."""
        prompts = [p for p, _ in self.data[task]["val"][:n]]
        tau = task_vector(self.loras)
        set_delta(self.loras, None)
        lora_scores = self.logits(prompts)[:, self.label_ids[task]]
        set_delta(self.loras, tau)
        dense_scores = self.logits(prompts)[:, self.label_ids[task]]
        set_delta(self.loras, None)
        return {"max_logit_diff": (lora_scores - dense_scores).abs().max().item(),
                "prediction_agreement": (lora_scores.argmax(-1) == dense_scores.argmax(-1)).float().mean().item()}

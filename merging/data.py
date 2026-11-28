"""Tasks, prompts, and dataset loading.

Every task is framed as next-token classification: an example becomes a prompt that ends
in "Answer:", and the label is a single word that should come next. That lets one causal
LM handle all tasks with the same loss (next-token cross-entropy) and the same evaluation
(compare the logits of the allowed label words).
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import Config

Example = tuple[str, int]  # (prompt, label index)


@dataclass(frozen=True)
class Task:
    source: str                       # which dataset the inputs come from
    template: Callable[[dict], str]   # raw row -> prompt string
    labels: tuple[str, ...]           # label index -> answer word (leading space matters for BPE)


TASKS: dict[str, Task] = {
    "sst2": Task(
        "sst2",
        lambda e: f"Review: {e['sentence']}\nQuestion: Is the sentiment of this review positive or negative?\nAnswer:",
        (" negative", " positive"),
    ),
    "agnews": Task(
        "agnews",
        lambda e: f"Article: {e['text']}\nQuestion: Which topic is this article about: World, Sports, Business, or Technology?\nAnswer:",
        (" World", " Sports", " Business", " Technology"),
    ),
    "mnli": Task(
        "mnli",
        lambda e: f"Premise: {e['premise']}\nHypothesis: {e['hypothesis']}\nQuestion: Does the premise imply the hypothesis? Answer yes, maybe, or no.\nAnswer:",
        (" yes", " maybe", " no"),
    ),
    # The conflict pair: same reviews, same answer words, opposite meaning.
    "sst2_pos": Task(
        "sst2",
        lambda e: f"Review: {e['sentence']}\nQuestion: Is this review positive? Answer yes or no.\nAnswer:",
        (" no", " yes"),   # label 1 (positive) -> yes
    ),
    "sst2_neg": Task(
        "sst2",
        lambda e: f"Review: {e['sentence']}\nQuestion: Is this review negative? Answer yes or no.\nAnswer:",
        (" yes", " no"),   # label 0 (negative) -> yes
    ),
}
MAIN = ("sst2", "agnews", "mnli")
CONFLICT = ("sst2_pos", "sst2_neg")


def _fake_rows(source: str, n: int, rng: np.random.Generator) -> list[dict]:
    """Stand-in data for smoke tests: same fields as the real datasets, with a simple learnable rule."""
    filler = "the a of film story news day people time world report movie plot".split()
    rows = []
    for _ in range(n):
        f = " ".join(rng.choice(filler, 6))
        if source == "sst2":
            y = int(rng.integers(2))
            w = rng.choice(["good", "great", "lovely"] if y else ["bad", "awful", "boring"])
            rows.append({"sentence": f"{f} {w} {f}", "label": y})
        elif source == "agnews":
            y = int(rng.integers(4))
            rows.append({"text": f"{f} {['election', 'football', 'market', 'software'][y]} {f}", "label": y})
        else:
            y = int(rng.integers(3))
            w = rng.choice(["cat", "dog", "bird"])
            hyp = {0: w, 1: "maybe " + rng.choice(["fish", "cow"]), 2: "not " + w}[y]
            rows.append({"premise": f"{f} {w}", "hypothesis": hyp, "label": y})
    return rows


def load_source(source: str, cfg: Config) -> dict[str, list[dict]]:
    """Raw rows for one dataset, split into train / val / test."""
    if cfg.smoke:
        rng = np.random.default_rng(cfg.seed)
        return {"train": _fake_rows(source, cfg.n_train, rng),
                "val": _fake_rows(source, cfg.n_val, rng),
                "test": _fake_rows(source, cfg.n_test, rng)}

    from datasets import load_dataset  # imported here so smoke tests don't need it
    if source == "sst2":    # test labels are hidden, so the official validation split is our test set
        train = load_dataset("stanfordnlp/sst2", split="train")
        test = load_dataset("stanfordnlp/sst2", split="validation")
    elif source == "agnews":
        train = load_dataset("fancyzhx/ag_news", split="train")
        test = load_dataset("fancyzhx/ag_news", split="test")
    elif source == "mnli":  # labels: 0 entailment, 1 neutral, 2 contradiction
        train = load_dataset("nyu-mll/glue", "mnli", split="train")
        test = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    else:
        raise ValueError(source)
    train = train.shuffle(seed=cfg.seed).select(range(cfg.n_train + cfg.n_val)).to_list()
    test = test.shuffle(seed=cfg.seed).select(range(min(cfg.n_test, len(test)))).to_list()
    return {"train": train[:cfg.n_train], "val": train[cfg.n_train:], "test": test}


def build_data(cfg: Config, task_names=tuple(TASKS)) -> dict[str, dict[str, list[Example]]]:
    """data[task][split] = list of (prompt, label). Each source dataset is loaded once and shared."""
    sources = {TASKS[t].source for t in task_names}
    raw = {s: load_source(s, cfg) for s in sources}
    return {t: {split: [(TASKS[t].template(row), row["label"]) for row in rows]
                for split, rows in raw[TASKS[t].source].items()}
            for t in task_names}

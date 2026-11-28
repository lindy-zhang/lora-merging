# lora-merging

Can one model hold several fine-tuned skills? This project fine-tunes LoRA experts on
Qwen2.5-0.5B for sentiment (SST-2), topic classification (AG News), and entailment (MNLI),
then compares three ways of merging their weights (averaging, task arithmetic, TIES)
against multitask training and sequential fine-tuning. It also tests a deliberately
conflicting pair of tasks to see when merging breaks.

**Status:** in progress.

## Layout

```
merging/
  config.py       experiment settings (full, dev, and smoke-test presets)
  data.py         tasks, prompts, dataset loading
  lora.py         LoRA from scratch and task-vector helpers
  experiment.py   model loading, fine-tuning, evaluation, caching
  merge.py        weight averaging, task arithmetic, TIES
  analysis.py     task-vector geometry, tables, plots
tests/            pytest checks on a tiny model and fake data (no GPU or downloads needed)
notebooks/
  run_experiments.ipynb   runs everything on Colab
```

## Running

Tests (laptop, about a minute):

```bash
pip install -r requirements.txt
pytest -q
```

Experiments: open `notebooks/run_experiments.ipynb` in Colab with a T4 GPU and run all.
Trained task vectors are cached to Google Drive, so reruns skip training.

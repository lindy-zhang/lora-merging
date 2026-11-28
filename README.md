# lora-merging

Can one model hold several fine-tuned skills? This project fine-tunes LoRA experts on
Qwen2.5-0.5B for sentiment (SST-2), topic classification (AG News), and entailment (MNLI),
then compares three ways of merging their weights (averaging, task arithmetic, TIES)
against multitask training and sequential fine-tuning.

**Status:** in progress.

## Layout

```
merging/
  config.py     experiment settings
  data.py       tasks, prompts, dataset loading
tests/          pytest checks that run on fake data (no GPU or downloads needed)
notebooks/      Colab notebook that runs the experiments
```

## Running the tests

```bash
pip install -r requirements.txt
pytest -q
```

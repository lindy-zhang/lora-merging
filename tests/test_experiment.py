"""End-to-end checks on the tiny smoke-test model (CPU, a few seconds, no downloads)."""
import pytest

from merging.config import Config
from merging.experiment import Experiment


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    return Experiment(Config.smoke_test(cache_dir=str(tmp_path_factory.mktemp("cache"))), device="cpu")


def test_fine_tuning_beats_the_base_model(exp):
    base = exp.evaluate(exp.zero, "sst2")
    tau = exp.train(["sst2"])
    assert exp.evaluate(tau, "sst2") > base + 0.2


def test_lora_path_and_dense_delta_path_agree(exp):
    exp.train(["agnews"])
    check = exp.check_delta_path("agnews")
    assert check["prediction_agreement"] == 1.0 and check["max_logit_diff"] < 1e-4


def test_sequential_returns_one_task_vector_per_stage(exp):
    stages = exp.train_sequential(["sst2", "agnews"])
    assert len(stages) == 2 and set(stages[0]) == set(exp.loras)


def test_cache_returns_identical_result_without_retraining(exp):
    calls = []
    def fit():
        calls.append(1)
        return exp.train(["mnli"], steps=20)
    first = exp.cached("expert-mnli", fit, tasks=["mnli"])
    second = exp.cached("expert-mnli", fit, tasks=["mnli"])
    assert len(calls) == 1
    assert all((first[k] == second[k]).all() for k in first)

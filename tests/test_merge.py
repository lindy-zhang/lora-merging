import torch

from merging.analysis import cosine_matrix, sign_conflict_matrix
from merging.merge import merge_average, merge_task_arithmetic, merge_ties, tune_lambda


def tv(*values):
    return {"w": torch.tensor([list(values)], dtype=torch.float32)}


def test_ties_matches_hand_worked_example():
    # w1: conflict (3 vs -1): TIES elects + and keeps 3; averaging would give 1
    # w2: agree (-1, -2): mean of both = -1.5
    # w3: tiny for both tasks: trimmed to 0
    # w4: agree (2, 2): 2
    merged = merge_ties([tv(3, -1, 0.1, 2), tv(-1, -2, 0.2, 2)], lam=1.0, density=0.5)
    assert torch.allclose(merged["w"], torch.tensor([[3.0, -1.5, 0.0, 2.0]]))


def test_averaging_is_task_arithmetic_with_lambda_one_over_T():
    taus = [tv(1, 2, 3), tv(-4, 5, 0), tv(0.5, 0.5, 0.5)]
    assert torch.allclose(merge_average(taus)["w"], merge_task_arithmetic(taus, 1 / 3)["w"])


def test_ties_with_full_density_and_no_conflicts_is_plain_mean_of_nonzeros():
    taus = [tv(1, 0, 2), tv(3, 4, 0)]
    # entries changed by only one task keep that task's full value (not divided by 2)
    assert torch.allclose(merge_ties(taus, lam=1.0, density=1.0)["w"], torch.tensor([[2.0, 4.0, 2.0]]))


def test_tune_lambda_picks_the_best_mean_score():
    taus = [tv(1.0), tv(1.0)]
    score = lambda d: {"a": -abs(d["w"].item() - 1.2), "b": 0.0}   # best when lam * 2 = 1.2
    best, curve = tune_lambda(merge_task_arithmetic, taus, score, [0.2, 0.6, 1.0])
    assert best == 0.6 and set(curve) == {0.2, 0.6, 1.0}


def test_geometry_diagnostics():
    a, b = tv(1, -2, 3, 0.1), tv(-1, 2, -3, -0.1)
    assert abs(cosine_matrix({"a": a, "b": b}).loc["a", "b"] + 1) < 1e-6      # exact opposites
    assert sign_conflict_matrix({"a": a, "b": a}).loc["a", "b"] == 0.0
    assert sign_conflict_matrix({"a": a, "b": b}).loc["a", "b"] == 1.0

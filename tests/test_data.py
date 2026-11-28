from merging.config import Config
from merging.data import CONFLICT, MAIN, TASKS, build_data

cfg = Config.smoke_test()
data = build_data(cfg)


def test_split_sizes():
    for t in TASKS:
        assert len(data[t]["train"]) == cfg.n_train
        assert len(data[t]["val"]) == cfg.n_val
        assert len(data[t]["test"]) == cfg.n_test


def test_prompts_and_labels_are_well_formed():
    for t, task in TASKS.items():
        for prompt, y in data[t]["train"][:50]:
            assert prompt.endswith("Answer:")
            assert 0 <= y < len(task.labels)


def test_conflict_pair_shares_inputs_but_flips_the_answer():
    pos, neg = (data[t]["train"] for t in CONFLICT)
    for (p1, y1), (p2, y2) in zip(pos[:50], neg[:50]):
        assert y1 == y2                                       # same underlying review label
        assert p1.split("\n")[0] == p2.split("\n")[0]         # same review text
        assert TASKS["sst2_pos"].labels[y1] != TASKS["sst2_neg"].labels[y2]   # opposite answer word


def test_main_tasks_cover_all_labels():
    for t in MAIN:
        seen = {y for _, y in data[t]["train"]}
        assert seen == set(range(len(TASKS[t].labels)))

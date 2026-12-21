from collections import Counter
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    import benchmark_sampled_hierarchy

    return benchmark_sampled_hierarchy


def test_preregistered_cases_and_williams_balance(bench):
    design = bench.protocol()
    assert {c["cells"] for c in design["cases"]} == {108, 172}
    assert len(design["cases"]) == 6
    for idx, c in enumerate(design["cases"]):
        j = int(c["wall_grading"])
        odd = (int(c["cells"] == 172) + j) % 2
        assert c["dt"] == 0.005 / c["cells"] and c["steps"] == 24 and c["warm_start"]
        assert (c["x_waves"], c["y_waves"], c["viscosity"]) == (1 + odd, 1, (0.04, 0.12)[odd])
        orders = bench.orders(bench.SEED, idx)
        assert all(len(set(column)) == 6 for column in zip(*orders))
        pairs = Counter(pair for row in orders for pair in zip(row, row[1:]))
        assert len(pairs) == 30 and set(pairs.values()) == {1}


def test_same_actions_cannot_support_neural_gain(bench):
    cases = []
    for case in bench.protocol()["cases"]:
        runs = {
            arm: dict(
                seconds=1.0 if arm == "sampled_ann" else 1.5, action_indices={"velocity": 5, "pressure": 2}
            )
            for arm in bench.ARMS
        }
        cases.append(dict(config=case, rounds=[dict(runs=runs) for _ in range(6)]))
    result = bench.summarize(cases, "test", False)
    assert result["ann_over_control_wall_ratios"]["fixed"] == pytest.approx(2 / 3)
    assert result["matched_lower_5_savings"] > 0.3
    assert not result["criterion_met"]
    assert set(result["different_action_pairs"].values()) == {0}


def test_same_correction_for_all_five_and_unmodified_fixed(bench, monkeypatch, tmp_path):
    seen = []

    class Model:
        def scores(self, inputs):
            return np.arange(10)

    monkeypatch.setattr(bench, "VelocitySelector", lambda path: Model())
    monkeypatch.setattr(bench, "choice", lambda *args: 0)
    np.savez(tmp_path / "knn.npz", dummy=[1])

    def simulate(cfg, backend, selector, *, structured, guess_policy, preconditioner_factory):
        seen.append(guess_policy.mode if guess_policy else None)
        assert (preconditioner_factory is None) == (guess_policy is None)
        assert structured
        if selector:
            for role in bench.ROLES:
                selector(None, role, None)
        linear = {
            r: {
                "solves": 2 * cfg.steps if r == "velocity" else cfg.steps + 1,
                "theta": 0.5,
                "max_relative_residual": 1e-11,
                "iterations": 2,
            }
            for r in bench.ROLES
        }
        return (
            {"linear": linear, "selection_seconds": {}, "diagnostics": [{}]},
            dict.fromkeys(("u", "v", "p"), 0.0),
            None,
        )

    monkeypatch.setattr(bench, "simulate", simulate)
    cfg = bench.Config(**bench.protocol(True)["cases"][0])
    for arm in bench.ARMS:
        bench.measure(cfg, arm, tmp_path, {}, "pyamg")
    assert seen == [None] + ["sampled"] * 5


def test_earlier_deadline_blocks_start(bench):
    import os

    path = Path(bench.__file__).with_name("sampled-hierarchy.pbs")
    env = {**os.environ, "NS_HIERARCHY_FROM": "/unused", "NS_STOP_EPOCH": "1"}
    assert subprocess.run(["bash", str(path)], env=env).returncode == 124

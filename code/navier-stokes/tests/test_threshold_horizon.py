from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
import benchmark_threshold_horizon as study


def test_replay_keeps_velocity_histories_independent(monkeypatch):
    guesses = []
    class Solver:
        def __init__(self, *args):
            pass
        def solve(self, rhs, initial_guess):
            guesses.append(None if initial_guess is None else initial_guess.item())
            return rhs.copy()
        def summary(self):
            return {"max_relative_residual": 0.}
        def close(self):
            pass
    monkeypatch.setattr(study, "AMGSolver", Solver)
    result = study.replay(None, [np.array([x]) for x in [1., 10., 3., 30., 5., 50.]],
                          "velocity", .5, 1e-9)
    assert guesses == [None, None, 1., 10., 5., 50.]
    assert len(result["solves"]) == 6


def test_every_prefix_uses_exact_setup_and_warm_solve_count():
    roles = {}
    for role in study.ROLES:
        n = study.nsolve(role, max(study.HORIZONS))
        samples = [[{"setup": 1. + j, "solves": list(range(1, n+1))} for _ in range(4)]
                   for j in range(len(study.THRESHOLDS))]
        roles[role] = {"features": [0.]*10, "samples": samples}
    records = [{"case": {"config": {"cells": 14}}, "roles": roles,
                "baseline_seconds": {str(h): [10., 10.] for h in study.HORIZONS}}]
    for row in study.rows_for(records):
        n = study.nsolve(row["role"], row["h"])
        np.testing.assert_array_equal(row["total"], 1. + np.arange(6) + n*(n+1)//2)
        assert row["cost_ratio"][study.BASE] == 1.

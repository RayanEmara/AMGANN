from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "cluster"))
    import small_data_curve
    import small_large_mesh
    return small_data_curve, small_large_mesh


def test_nested_training_indices(study):
    curve, _ = study
    cells = np.tile([24, 30, 36, 42, 48, 56, 64, 72, 80, 88], 500)
    np.testing.assert_array_equal(curve.training_indices(cells), np.arange(len(cells)))
    for seed in curve.SEEDS:
        order = curve.training_indices(cells, seed)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(cells)))
        for n in curve.SIZES:
            counts = np.unique(cells[order[:n]], return_counts=True)[1]
            assert np.all(counts == n // 10)


def test_balanced_mesh_comparison(study):
    _, large = study
    for i in range(12):
        orders = large.orders(i)
        assert all(set(column) == set(large.ARMS) for column in zip(*orders))
        assert {pair for row in orders for pair in zip(row, row[1:])} == set(permutations(large.ARMS, 2))
    case = {"arms": {a: {"pair": [.1, .3], "seconds": [v] * 4}
                     for a, v in zip(large.ARMS, [10, 9, 8, 7])}}
    summary = large.compare([case])
    assert summary["train5000_vs_fixed"]["gain"] == pytest.approx(.3)
    assert summary["train5000_vs_train500"]["gain"] == pytest.approx(.125)
    assert summary["train5000_vs_constant"]["same_choices"] == 1
    case["arms"]["train5000"] = None
    assert large.compare([case])["train5000_vs_fixed"] is None


def test_small_model_replay_results(study):
    curve, _ = study
    folder = ROOT / "checkpoints/warped-50k-cuda"
    saved = json.loads((ROOT / "results/small-selector/curve.json").read_text())
    x, _, t, wall, split, _ = curve.load_data(folder / "data.npz", "petsc-cuda", "50k")
    test = split == "test"
    picks = curve.VelocitySelector(folder / "baseline.npz").scores(x[test]).argmin(-1)
    gain = curve.score(picks, t[test], wall[test])["projected_gain_vs_fixed"]
    full = saved["prefix"]["5000"]
    assert full["runs"][0]["seed"] == 7
    assert full["runs"][0]["gain"] == pytest.approx(gain)
    assert saved["resampled"]["5000"] == full
    assert len(full["runs"]) == len(curve.SEEDS)
    assert full["gain_mean"] == pytest.approx(np.mean([r["gain"] for r in full["runs"]]))


def test_baseline_cpu_timing(study):
    curve, _ = study
    folder = ROOT / "checkpoints/warped-50k"
    saved = json.loads((ROOT / "results/small-selector/cpu-timing.json").read_text())
    assert saved["parameters"] == 142
    x, _, _, _, split, _ = curve.load_data(folder / "data.npz", "pyamg", "50k")
    picks = curve.VelocitySelector(folder / "baseline.npz").scores(x[split == "test"]).argmin(-1)
    actual = [[case["thresholds"][role] for role in ("velocity", "pressure")] for case in saved["cases"]]
    np.testing.assert_array_equal(actual, np.asarray(curve.THRESHOLDS)[picks])


def test_saved_gpu_runs(study):
    _, large = study
    folder = ROOT / "results/small-selector/large-mesh"
    design = json.loads((folder / "design.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    assert design["sha256"] == large.WEIGHTS
    assert len(design["cases"]) == 12
    cases = []
    for i, case in enumerate(design["cases"]):
        packet = json.loads((folder / f"case-{i:02}.json").read_text())
        assert packet["case"] == case and packet["index"] == i
        for row in [packet["warmup"], *packet["rounds"]]:
            assert set(row["runs"]) == set(large.ARMS)
            for run in row["runs"].values():
                assert "failure" not in run and run["cfl_bound"] <= .5
                diff = run["field_differences"]
                assert max(diff["u"], diff["v"]) <= 1e-6 and diff["p"] <= 1e-5
                for role, count in (("velocity", 48), ("pressure", 25)):
                    solver = run["linear"][role]
                    assert solver["solves"] == count and solver["matrix_type"] == "seqaijcusparse"
                    assert solver["vector_type"] == "seqcuda" and solver["preconditioner"] == "hypre"
        cases.append(large.summarize(packet))
    assert cases == summary["cases"]
    for size in ("all", "104", "200", "320"):
        rows = [r for r in cases if size == "all" or str(r["case"]["config"]["cells"]) == size]
        expected = summary["all"] if size == "all" else summary["by_size"][size]
        for key, values in large.compare(rows).items():
            assert values == pytest.approx(expected[key], abs=1e-14)

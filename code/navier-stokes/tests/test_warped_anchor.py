from collections import Counter
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    import benchmark_warped_anchor

    return benchmark_warped_anchor


def test_original_and_fresh_design_and_carryover(study):
    d = study.preregistration()
    for i, spec in enumerate(d["cases"]):
        cfg = spec["case"]["config"]
        assert cfg["cells"] == (52, 46, 58)[i] and cfg["viscosity"] == 0.035
        assert (
            cfg["dt"] == 0.0025 / cfg["cells"]
            and cfg["steps"] == 24
            and cfg["rtol"] == 1e-9
            and cfg["warm_start"]
        )
        assert spec["case"]["strength"] == 0.28 and spec["blocks"] == (2, 1, 1)[i]
        for b in range(spec["blocks"]):
            orders = study.orders(i, b)
            assert all(len(set(column)) == 6 for column in zip(*orders))
            pairs = Counter(p for row in orders for p in zip(row, row[1:]))
            assert len(pairs) == 30 and set(pairs.values()) == {1}


def test_identical_solver_actions_and_paired_direction(study):
    def runs(i):
        return {
            a: {"seconds": (10.0 if a == "ann" else 9.0 if i < 4 else 30.0), "pair": [0.3, 0.3]}
            for a in study.ARMS
        }

    entry = {"ready": {"runs": runs(0)}, "case": {}, "group": "posthoc_anchor_replication"}
    rows = [{"runs": runs(i)} for i in range(6)]
    result = study.summarize(entry, rows)
    assert result["ann_vs"]["hardcoded"]["identical_actions"]
    assert result["ann_vs"]["constant"]["paired_wins"] == 2
    assert result["ann_vs"]["constant"]["median_paired_ratio"] > 1
    rows[-1]["runs"]["ann"]["pair"] = [0.5, 0.3]
    with pytest.raises(ValueError, match="changed action"):
        study.summarize(entry, rows)


def test_source_and_pbs_expiration(study, tmp_path):
    base = Path(study.__file__).resolve().parents[1]
    study.archive(base / "checkpoints/warped-threshold", tmp_path)
    assert (tmp_path / "model.npz").is_file()
    assert (
        subprocess.run(
            ["bash", str(base / "cluster/warped-anchor.pbs")], env={**os.environ, "NS_STOP_EPOCH": "1"}
        ).returncode
        == 124
    )

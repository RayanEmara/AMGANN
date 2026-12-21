from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def mixed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    import benchmark_mixed_mesh

    return benchmark_mixed_mesh


def test_prespecified_strata_and_split(mixed):
    d = mixed.protocol()
    train, test = d["train"], d["test"]
    assert len(train) == 144 and len(test) == 36
    assert {c["config"]["cells"] for c in train}.isdisjoint(c["config"]["cells"] for c in test)
    assert {c["config"]["viscosity"] for c in train}.isdisjoint(c["config"]["viscosity"] for c in test)
    for cases in (train, test):
        for size in {c["config"]["cells"] for c in cases}:
            for stratum in mixed.STRATA:
                rows = [c for c in cases if c["config"]["cells"] == size and c["stratum"] == stratum]
                assert {c["config"]["steps"] for c in rows} == {6, 12, 24}
                assert all(bool(c["grading"]) == (stratum in ("combined", "graded")) for c in rows)
                assert all(bool(c["strength"]) == (stratum in ("combined", "warped")) for c in rows)


def test_mesh_reductions_and_certificate(mixed):
    from ns_amg.warped_mesh import warped_mesh

    for warp in (0, 0.8):
        actual, bounds = mixed.geometry(15, 0, warp)
        expected, old_bounds = warped_mesh(15, warp)
        np.testing.assert_allclose(actual.p, expected.p)
        assert bounds["minimum_singular_bound"] == pytest.approx(old_bounds["minimum_singular_bound"])
    mesh, certificate = mixed.geometry(15, 2.0, 0.8)
    assert certificate["minimum_singular_bound"] > 0
    assert np.all(
        np.any((mesh.p[:, mesh.boundary_nodes()] == 0) | (mesh.p[:, mesh.boundary_nodes()] == 1), axis=0)
    )


def test_gate_requires_ann_increment_and_excludes_failed_policies(mixed):
    from mixed_mesh_models import assess

    def example(n, stratum):
        ratios = dict(fixed=1.0, constant=0.95, rule=0.9, knn=0.86, forest=0.85, ann=0.849, oracle=0.8)
        return {"case": {"config": {"cells": n}, "stratum": stratum}, "ratios": ratios}

    cv = [example(n, s) for n in (5, 10, 15) for s in mixed.STRATA]
    assert not assess(cv)["run_test"]
    for report in cv:
        report["ratios"]["ann"] = 0.81
    assert assess(cv)["run_test"]
    cv[-1]["ratios"]["ann"] = None
    assert not assess(cv)["run_test"]

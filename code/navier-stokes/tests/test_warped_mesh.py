from dataclasses import replace

import numpy as np
import pytest

from ns_amg.fem import Config, simulate
from ns_amg.warped_mesh import warped_mesh


def test_identity_warp_reproduces_original_fields():
    cfg = Config(cells=8, steps=3, dt=.0001, warm_start=True)
    mesh, certificate = warped_mesh(cfg.cells, 0)
    _, expected, _ = simulate(cfg, "pyamg")
    _, actual, _ = simulate(cfg, "pyamg", mesh=mesh)
    assert certificate["minimum_singular_bound"] == pytest.approx(1.)
    for component in ("u", "v", "p"):
        np.testing.assert_array_equal(actual[component], expected[component])
    with pytest.raises(ValueError, match="reference element quadrature"):
        simulate(cfg, "pyamg", structured=True, mesh=mesh)


def test_warped_geometry_certifies_boundary_cfl_and_manufactured_refinement():
    for bad in (1., -.01, np.nan):
        with pytest.raises(ValueError):
            warped_mesh(9, bad)
    original = Config(cells=12, steps=6, dt=.0002, warm_start=True)
    errors = []
    for k in (1, 2):
        cfg = replace(original, cells=k*original.cells, steps=k*original.steps, dt=original.dt/k)
        mesh, certificate = warped_mesh(cfg.cells, .85)
        assert certificate["minimum_singular_bound"] > .6
        b = mesh.p[:, mesh.boundary_nodes()]
        assert np.all(np.any((b == 0) | (b == 1), axis=0))
        result, _, _ = simulate(cfg, "pyamg", mesh=mesh)
        for d in result["diagnostics"]:
            assert np.sqrt(2)*d["cfl"] / certificate["minimum_singular_bound"] < .5
            assert d["weak_divergence"] < 1e-8
        errors.append([d["velocity_l2_error"], d["pressure_l2_error"]])
    assert np.all(np.array(errors[1]) < errors[0])


def test_protocol_holds_out_all_test_sizes_and_deformations(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    from benchmark_warped_thresholds import study_design

    design = study_design()
    train, test = design["train"], design["test"]
    assert {c["config"]["cells"] for c in train}.isdisjoint(c["config"]["cells"] for c in test)
    assert {c["strength"] for c in train}.isdisjoint(c["strength"] for c in test)
    assert all(c["config"]["warm_start"] and c["config"]["rtol"] == 1e-9 for c in train + test)


def test_warped_driver_rejects_physical_cfl_violation(monkeypatch):
    from dataclasses import asdict
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    from benchmark_warped_thresholds import simulate_case

    cfg = Config(cells=8, steps=1, dt=.0035, warm_start=True)
    with pytest.raises(RuntimeError, match="Conservative warped-grid CFL"):
        simulate_case({"config": asdict(cfg), "strength": .85})

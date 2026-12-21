import numpy as np
import pytest

from ns_amg.fem import Config, Discretization
from ns_amg.level_strength import rs_hierarchy
from ns_amg.linear import AMGSolver
from ns_amg.warped_mesh import warped_mesh


@pytest.mark.parametrize("role", ["velocity", "pressure"])
@pytest.mark.parametrize("theta", [.025, .5, .9])
def test_scalar_schedule_reproduces_the_normal_rs_hierarchy(role, theta):
    cfg = Config(cells=13, warm_start=True)
    mesh, _ = warped_mesh(cfg.cells, .7)
    d = Discretization(cfg, mesh=mesh)
    a = d.predictor if role == "velocity" else d.pressure_matrix
    stock = AMGSolver(a, theta=theta, backend="pyamg")
    multilevel, thresholds, _ = rs_hierarchy(a, theta, 0)
    assert len(multilevel.levels) == len(stock.hierarchy.levels)
    assert all(v == theta for v in thresholds)
    for expected, actual in zip(stock.hierarchy.levels, multilevel.levels):
        for field in ("A", "P", "R"):
            if hasattr(expected, field):
                x, y = getattr(expected, field), getattr(actual, field)
                np.testing.assert_array_equal(x.indptr, y.indptr)
                np.testing.assert_array_equal(x.indices, y.indices)
                np.testing.assert_array_equal(x.data, y.data)
        if hasattr(expected, "splitting"):
            np.testing.assert_array_equal(expected.splitting, actual.splitting)
    rng = np.random.default_rng(418)
    b, x0 = rng.normal(size=a.shape[0]), rng.normal(size=a.shape[0])
    alternate = AMGSolver(a, theta=theta, backend="pyamg", preconditioning_matrix=multilevel.aspreconditioner())
    np.testing.assert_array_equal(stock.solve(b, initial_guess=x0), alternate.solve(b, initial_guess=x0))
    assert stock.summary()["iterations"] == alternate.summary()["iterations"]


def test_coarse_decision_uses_actual_second_matrix_once():
    d = Discretization(Config(cells=16))
    seen = []
    def choose(a, fine):
        seen.append(a)
        return 2
    hierarchy, thresholds, code = rs_hierarchy(d.pressure_matrix, .1, 0, choose_coarse=choose)
    assert len(seen) == 1 and seen[0] is hierarchy.levels[1].A
    assert code == 2 and len(thresholds) >= 2

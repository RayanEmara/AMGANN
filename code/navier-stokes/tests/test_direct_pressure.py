import numpy as np
import pytest

from ns_amg import fem
from ns_amg.direct_pressure import TensorPressureSolver
from ns_amg.warped_mesh import warped_mesh


def test_direct_pressure_replaces_only_pressure_amg_and_preserves_flow(monkeypatch):
    cfg = fem.Config(cells=9, wall_grading=1.4, warm_start=True, steps=6, dt=.0002)
    baseline, reference, _ = fem.simulate(cfg, 'pyamg', structured=True)
    actual_amg = fem.AMGSolver
    allocated, selected, prepared = [], [], []
    def counted(*args, **kwargs):
        allocated.append(args[0].shape)
        return actual_amg(*args, **kwargs)
    def selector(matrix, role, horizon):
        selected.append(role)
        return .5
    def preconditioner(d, role, matrix):
        prepared.append(role)
    monkeypatch.setattr(fem, 'AMGSolver', counted)
    report, fields, (matrices, seq) = fem.simulate(cfg, 'pyamg', selector, True, structured=True,
        preconditioner_factory=preconditioner, direct_pressure_factory=TensorPressureSolver)
    assert selected == prepared == ['velocity']
    assert allocated == [matrices['velocity'].shape]
    assert len(seq['pressure']) == cfg.steps+1
    op = report['linear']['pressure']
    assert op['solves'] == op['direct_applications'] == cfg.steps+1 and op['iterations'] == 0
    assert op['execution'] == 'host-cpu' and op['max_tolerance_ratio'] <= 1
    for k,tol in [('u',1e-6),('v',1e-6),('p',1e-5)]:
        np.testing.assert_allclose(fields[k], reference[k], atol=tol, rtol=0)
    assert len(report['diagnostics']) == len(baseline['diagnostics'])


def test_direct_pressure_rejects_nonseparable_geometry():
    d = fem.Discretization(fem.Config(cells=8), mesh=warped_mesh(8,.7)[0])
    with pytest.raises(ValueError, match='ordered rectangular'):
        TensorPressureSolver(d,d.pressure_matrix)


def test_tensor_solver_rejects_nonfinite_rhs():
    d = fem.Discretization(fem.Config(cells=6))
    op = TensorPressureSolver(d,d.pressure_matrix)
    with pytest.raises(RuntimeError,match='true residual'):
        op.solve(np.full(d.pressure_matrix.shape[0], np.nan))

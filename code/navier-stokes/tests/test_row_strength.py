import numpy as np
import pyamg
import pytest
from pyamg.strength import classical_strength_of_connection

from ns_amg.fem import Config, Discretization
from ns_amg.row_strength import graph, hierarchy, policy, strength
from ns_amg.warped_mesh import warped_mesh


@pytest.mark.parametrize('role', ['predictor', 'pressure_matrix'])
def test_rowwise_strength_matches_stock_rs_at_constant_half(role):
    d = Discretization(Config(cells=12), mesh=warped_mesh(12, .71)[0])
    a = getattr(d, role)
    a.sort_indices()
    original = pyamg.ruge_stuben_solver(a, strength=('classical', {'theta': .5}), keep=True)
    rowwise = hierarchy(a, policy({'type': 'scalar', 'theta': .5}), inspect=True)
    assert len(rowwise.levels) == len(original.levels)
    for left, right in zip(rowwise.levels, original.levels):
        for field in ('A', 'C', 'P', 'R'):
            if hasattr(left, field) or hasattr(right, field):
                x, y = getattr(left, field), getattr(right, field)
                np.testing.assert_array_equal(x.indptr, y.indptr)
                np.testing.assert_array_equal(x.indices, y.indices)
                np.testing.assert_array_equal(x.data, y.data)
        if hasattr(left, 'splitting'):
            np.testing.assert_array_equal(left.splitting, right.splitting)
    b = np.random.default_rng(735).normal(size=a.shape[0])
    np.testing.assert_array_equal(original.aspreconditioner() @ b, rowwise.aspreconditioner() @ b)
    rows, diag, peaks, x = graph(a)
    t = np.where(x[:, 0] > 0, .1, .7)
    s = strength(a, rows, diag, peaks, t)
    for threshold in (.1, .7):
        indices = np.flatnonzero(t == threshold)
        expected = classical_strength_of_connection(a, theta=threshold)[indices]
        assert (s[indices] != expected).nnz == 0

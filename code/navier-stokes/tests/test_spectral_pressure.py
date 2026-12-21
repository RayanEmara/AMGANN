import numpy as np
import pytest

from ns_amg.fem import Config, Discretization
from ns_amg.spectral_pressure import mixed_factors, pressure_inverse


@pytest.mark.parametrize('grading', [0., 1.65])
def test_tensor_operators_match_assembled_schur_and_pinned_solution(grading):
    d = Discretization(Config(cells=7, wall_grading=grading))
    x, y = (np.unique(z) for z in d.pressure.doflocs)
    kx, mx = mixed_factors(x)
    ky, my = mixed_factors(y)
    np.testing.assert_allclose(np.kron(kx, my) + np.kron(mx, ky),
                               d.schur.toarray(), atol=1e-13, rtol=1e-13)
    raw = np.random.default_rng(15).normal(size=d.pressure_matrix.shape[0])
    m = pressure_inverse(d, 'exact-tensor')
    np.testing.assert_allclose(d.pressure_matrix @ (m @ raw), raw, atol=8e-13, rtol=1e-12)


@pytest.mark.parametrize('mode', ['analytic', 'schur-diagonal', 'exact-tensor'])
def test_lifted_spectral_preconditioner_is_spd(mode):
    d = Discretization(Config(cells=6, wall_grading=1.25))
    m = pressure_inverse(d, mode)
    dense = m @ np.eye(m.shape[0])
    np.testing.assert_allclose(dense, dense.T, atol=5e-13)
    assert np.linalg.eigvalsh(dense).min() > 0

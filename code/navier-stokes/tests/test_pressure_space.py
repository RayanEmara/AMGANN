import numpy as np
import pytest

from ns_amg.fem import Config, Discretization
from ns_amg.pressure_space import PressureGuess, cosine_space, transfer


def test_pressure_transfer_preserves_pinned_node_order():
    cfg = Config(cells=9)
    d = Discretization(cfg)
    x, y = d.pressure.doflocs
    nodes = np.linspace(0., 1., 6)
    field = 3. + 2. * nodes[:, None] + nodes[None, :]**2
    actual = transfer(field[None, :, :], cfg.cells)
    np.testing.assert_allclose(actual[:, 0], (2. * x + y**2)[1:], atol=1e-12)


@pytest.mark.parametrize("origin", ["linear", "online"])
def test_galerkin_correction_annuls_coarse_residual(origin):
    cfg = Config(cells=7)
    matrix = Discretization(cfg).pressure_matrix
    policy = PressureGuess("cosine", cfg, 4, path=None, origin=origin)
    policy.selector(matrix, "pressure", 3)
    modes = cosine_space(cfg.cells, 4)
    rng = np.random.default_rng(7134)
    for _ in range(4):
        known = rng.normal(size=matrix.shape[0])
        rhs = matrix @ known
        guess = policy.predict("p", rhs)
        np.testing.assert_allclose(modes.T @ (rhs - matrix @ guess), 0., atol=1e-11)
        policy.observe("p", rhs, known)

import numpy as np
from scipy.linalg import solve

from ns_amg.fem import Config, Discretization
from ns_amg.velocity_stencil import GROUP_SUM, Stencil


def test_one_matvec_reproduces_local_dirichlet_inverse():
    cfg = Config(cells=8)
    d = Discretization(cfg)
    stencil = Stencil(d, d.predictor)
    operator = stencil.assemble(stencil.patch, *stencil.pattern())
    rhs = np.random.default_rng(280).normal(size=d.predictor.shape[0])
    result = operator @ rhs
    # Interior representative patches are independent of grid translation.
    interior = np.flatnonzero((stencil.neighbors < len(rhs)).all(axis=1))
    for kind in range(4):
        row = interior[stencil.kind[interior] == kind][0]
        patch = stencil.neighbors[row]
        expected = solve(d.predictor[patch][:, patch].toarray(), rhs[patch], assume_a="pos")
        np.testing.assert_allclose(result[row], expected[patch == row][0], rtol=1e-11, atol=1e-12)


def test_zero_extension_matches_training_features_at_boundary():
    cfg = Config(cells=7)
    d = Discretization(cfg)
    stencil = Stencil(d, d.predictor)
    rng = np.random.default_rng(713)
    coefficients = rng.normal(size=(4, 9))
    rhs = rng.normal(size=d.predictor.shape[0])
    operator = stencil.assemble(coefficients, *stencil.pattern())
    features = np.r_[rhs * stencil.inv_diag, 0.][stencil.neighbors] @ GROUP_SUM
    expected = (features * coefficients[stencil.kind]).sum(axis=1)
    np.testing.assert_allclose(operator @ rhs, expected, rtol=1e-12, atol=1e-12)

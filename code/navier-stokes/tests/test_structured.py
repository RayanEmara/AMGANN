import numpy as np
import pytest

from ns_amg.fem import Config, Discretization, exact, forcing
from ns_amg.structured import StructuredDiscretization


@pytest.mark.parametrize("grading", [0.0, 1.5])
def test_structured_quadrature_matches_finite_element_assembly(grading):
    cfg = Config(cells=9, wall_grading=grading, dt=0.0003, x_waves=2)
    reference = Discretization(cfg)
    structured = StructuredDiscretization(cfg)
    rng = np.random.default_rng(905)
    u, v = rng.normal(size=(2, len(reference.free)))
    p = rng.normal(size=reference.pressure.N)
    for t in (0.0, 0.27):
        np.testing.assert_allclose(structured.momentum_rhs(u, v, t),
                                   reference.momentum_rhs(u, v, t), rtol=1e-13, atol=1e-13)
        actual = structured.diagnostics(u, v, p, t)
        expected = reference.diagnostics(u, v, p, t)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-13, atol=1e-13)


def test_multimode_forcing_satisfies_momentum_equation():
    x = np.array([[.173, .432, .786], [.389, .218, .743]])
    t, nu, step = .126, .07, 1e-5
    def field(coords, time):
        return np.array(exact(coords, time, 2, 3))
    state = field(x, t)
    velocity_t = (field(x, t + step) - field(x, t - step))[:2] / (2 * step)
    force = velocity_t.copy()
    for axis in (0, 1):
        delta = np.zeros_like(x)
        delta[axis] = step
        plus, minus = field(x + delta, t), field(x - delta, t)
        grad = (plus - minus) / (2 * step)
        force += state[axis] * grad[:2] - nu * (plus - 2 * state + minus)[:2] / step**2
        force[axis] += grad[2]
    np.testing.assert_allclose(force, forcing(x, t, nu, 2, 3), atol=2e-6, rtol=1e-6)

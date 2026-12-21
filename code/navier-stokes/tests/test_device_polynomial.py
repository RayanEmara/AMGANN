"""Exercise native PETSc vector operations against the host polynomial."""
import numpy as np
import pytest

from ns_amg.device_polynomial import DevicePolynomial
from ns_amg.fem import Config, Discretization, simulate
from ns_amg.velocity_polynomial import VelocityPolynomial

PETSc = pytest.importorskip("petsc4py.PETSc")


def test_native_petsc_guess_matches_host_polynomial():
    d = Discretization(Config(cells=8))
    matrix = d.predictor
    mat = PETSc.Mat().createAIJ(size=matrix.shape, csr=(matrix.indptr, matrix.indices, matrix.data),
                                comm=PETSc.COMM_SELF)
    x, b = mat.createVecs()
    host, device = VelocityPolynomial("chebyshev"), DevicePolynomial("chebyshev")
    rng = np.random.default_rng(18)
    try:
        for method in (host, device):
            method.bind(d, "velocity", matrix)
        for _ in range(4):
            rhs = rng.normal(size=matrix.shape[0])
            expected = host.predict("u", rhs)
            guess = device.predict("u", rhs)
            x.getArray()[:] = 0 if guess.values is None else guess.values
            b.getArray()[:] = rhs
            guess.refine(mat, b, x)
            np.testing.assert_allclose(x.getArray(), expected, rtol=3e-12, atol=3e-12)
            previous = rng.normal(size=rhs.size)
            for method in (host, device):
                method.observe("u", rhs, previous)
    finally:
        device.close()
        b.destroy()
        x.destroy()
        mat.destroy()


@pytest.mark.parametrize("mode", ["chebyshev", "least_squares"])
def test_petsc_corrected_trajectory_matches_warm_amg(mode):
    cfg = Config(cells=9, viscosity=.07, steps=6, dt=.00015, warm_start=True)
    _, ref, _ = simulate(cfg, "petsc", structured=True)
    guess = DevicePolynomial(mode)
    try:
        report, actual, _ = simulate(cfg, "petsc", structured=True, guess_policy=guess,
                                     preconditioner_factory=guess.bind)
    finally:
        guess.close()
    for role, n in (("velocity", 12), ("pressure", 7)):
        assert report["linear"][role]["solves"] == n
    for name, tol in (("u", 1e-6), ("v", 1e-6), ("p", 1e-5)):
        np.testing.assert_allclose(actual[name], ref[name], atol=tol, rtol=0)

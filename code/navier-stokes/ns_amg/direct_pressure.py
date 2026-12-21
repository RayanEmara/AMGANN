"""Certified CPU fast diagonalization of the pinned rectangular Q2/Q1 pressure system."""
from time import perf_counter

import numpy as np

from .spectral_pressure import pressure_inverse


class TensorPressureSolver:
    def __init__(self, discretization, matrix):
        start = perf_counter()
        n = discretization.config.cells + 1
        coords = discretization.pressure.doflocs
        x, y = coords.reshape(2, n, n)
        if not (np.all(x == x[:, :1]) and np.all(y == y[:1, :])
                and np.all(np.diff(x[:, 0]) > 0) and np.all(np.diff(y[0]) > 0)
                and matrix.shape == (n*n-1, n*n-1)):
            raise ValueError("Exact pressure requires ordered rectangular tensor-product nodes and vertex-zero pin")
        self.matrix = matrix
        self.inverse = pressure_inverse(discretization, "exact-tensor")
        self.rtol = discretization.config.rtol
        self.setup_seconds = perf_counter() - start
        self.solve_seconds = self.apply_seconds = self.verify_seconds = 0.
        self.solves = self.applications = 0
        self.max_relative_residual = self.max_tolerance_ratio = 0.

    def solve(self, rhs):
        start = perf_counter()
        norm = np.linalg.norm(rhs)
        tol = max(1e-13, self.rtol * norm)
        residual = rhs
        result = None
        for _ in range(3):
            tic = perf_counter()
            delta = self.inverse @ residual
            result = delta if result is None else result + delta
            self.apply_seconds += perf_counter() - tic
            self.applications += 1
            tic = perf_counter()
            residual = rhs - self.matrix @ result
            error = np.linalg.norm(residual)
            self.verify_seconds += perf_counter() - tic
            if np.isfinite(error) and error <= tol:
                break
        else:
            raise RuntimeError(f"Tensor pressure failed true residual check: {error:g} vs {tol:g}")
        self.solve_seconds += perf_counter() - start
        self.solves += 1
        self.max_relative_residual = max(self.max_relative_residual, float(error / max(norm, 1e-30)))
        self.max_tolerance_ratio = max(self.max_tolerance_ratio, float(error / tol))
        return result

    def summary(self):
        return {"method": "direct-tensor", "execution": "host-cpu", "preconditioner": None,
                "theta": None, "matrix_type": "scipy-csr", "vector_type": "numpy-host",
                "setup_seconds": self.setup_seconds, "solve_seconds": self.solve_seconds,
                "apply_seconds": self.apply_seconds, "verify_seconds": self.verify_seconds,
                "solves": self.solves, "iterations": 0, "direct_applications": self.applications,
                "max_relative_residual": self.max_relative_residual, "max_tolerance_ratio": self.max_tolerance_ratio}

    def close(self):
        self.inverse = None

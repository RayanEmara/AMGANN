"""Recycle a pressure solve's converged solution or its inner PCG directions."""
from collections import deque

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator

from .linear import AMGSolver


class PressureRecycling:
    """Warm CG with an orthogonal projection onto previous pressure RHS images.

    Each basis vector z is paired with q = A z. Double modified projection
    orthonormalizes the q's, so Z Q^T r minimizes the true initial residual
    norm for the available directions. No pressure RHS from the current
    time step participates in constructing the basis until after its solve.
    """

    def __init__(self, method, max_rank=256):
        if method not in ("fischer", "krylov", "fischer_deflated", "krylov_deflated"):
            raise ValueError(f"Unknown recycling method: {method}")
        self.method, self.max_rank = method, max_rank
        self.deflated = method.endswith("_deflated")
        self.capture_inner = method.startswith("krylov")
        self.iterations = 0
        self.history = {c: deque(maxlen=2) for c in ("u", "v", "p")}
        self.rank, self.inner, self.steps = 0, [], []
        self.base_solver = None

    def bind(self, d, role, matrix):
        if role != "pressure":
            return None
        self.matrix = matrix
        # Work with small contiguous sets of columns; equal storage dimensions
        # for each control. Newly admitted basis vectors occupy one column.
        self.z = np.empty((matrix.shape[0], self.max_rank), order="F")
        self.q = np.empty_like(self.z, order="F")
        if self.capture_inner or self.deflated:
            self.base_solver = AMGSolver(matrix, theta=0.5, backend="pyamg", rtol=d.config.rtol)

            def cycle(r):
                if self.deflated and self.rank:
                    # Symmetric positive definite two-level preconditioner.
                    # Z solves the coarse update and Q = A Z supplies both
                    # fine-level projectors, avoiding extra A matvecs.
                    zspace, images = self.z[:, :self.rank], self.q[:, :self.rank]
                    coefficients = cho_solve(self.coarse, zspace.T @ r, check_finite=False)
                    fine = self.base_solver.preconditioner @ (r - images @ coefficients)
                    coefficients -= cho_solve(self.coarse, images.T @ fine, check_finite=False)
                    z = fine + zspace @ coefficients
                else:
                    z = self.base_solver.preconditioner @ r
                self.iterations += 1
                if self.capture_inner:
                    self.inner.append(z.copy())
                return z

            return LinearOperator(matrix.shape, matvec=cycle, dtype=float)
        return None

    def insert(self, direction):
        if self.rank == self.max_rank:
            raise RuntimeError("Recycling screening rank budget exhausted")
        z = direction.copy()
        q = self.matrix @ z
        norm = np.linalg.norm(q)
        if norm == 0:
            return False
        if self.rank:
            qbasis, zbasis = self.q[:, :self.rank], self.z[:, :self.rank]
            # Recompute the true image after subtracting the z-space update.
            # Recursive q updates alone can drift on nearly dependent solves.
            for _ in range(3):
                z -= zbasis @ (qbasis.T @ q)
                q = self.matrix @ z
                length = np.linalg.norm(q)
                if length <= 1e-9 * norm:
                    return False
                if np.linalg.norm(qbasis.T @ q) <= 1e-10 * length:
                    break
            else:
                return False
        z /= np.linalg.norm(q)
        q = self.matrix @ z
        length = np.linalg.norm(q)
        self.z[:, self.rank] = z / length
        self.q[:, self.rank] = q / length
        self.rank += 1
        return True

    def predict(self, component, rhs):
        hist = self.history[component]
        guess = None if not hist else hist[-1]
        if len(hist) == 2:
            guess = 2 * hist[-1] - hist[-2]
        if component != "p":
            return guess
        self.origin = guess
        residual = rhs if guess is None else rhs - self.matrix @ guess
        self.iterations = 0
        if self.rank:
            if self.deflated:
                gram = self.z[:, :self.rank].T @ self.q[:, :self.rank]
                self.coarse = cho_factor((gram + gram.T) / 2, check_finite=False)
            correction = self.z[:, :self.rank] @ (self.q[:, :self.rank].T @ residual)
            guess = correction if guess is None else guess + correction
        actual = rhs if guess is None else rhs - self.matrix @ guess
        self.steps.append({"rank": self.rank, "warm_residual": float(np.linalg.norm(residual)),
                           "projected_residual": float(np.linalg.norm(actual))})
        return guess

    def observe(self, component, rhs, solution):
        self.history[component].append(solution)
        if component != "p":
            return
        innovation = solution if self.origin is None else solution - self.origin
        self.insert(innovation)
        for direction in self.inner:
            self.insert(direction)
        if self.capture_inner or self.deflated:
            self.steps[-1]["iterations"] = self.iterations
        self.steps[-1]["retained_rank"] = self.rank
        self.inner.clear()

    def close(self):
        if self.base_solver is not None:
            self.base_solver.close()

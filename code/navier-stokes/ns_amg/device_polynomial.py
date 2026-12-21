"""Apply a velocity warm-start correction on the PETSc matrix's native device."""
from functools import partial

import numpy as np

from .linear import PetscInitialGuess
from .velocity_polynomial import DEGREE, VelocityPolynomial


class DevicePolynomial(VelocityPolynomial):
    """Run polynomial SpMVs in the same memory space as the final CG solve."""

    def __init__(self, mode, path=None):
        self.fit_residual = mode == "least_squares"
        self.multi_dot = True
        super().__init__("chebyshev" if self.fit_residual else mode, path)
        self.vectors = []

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component == "p":
            return guess
        return PetscInitialGuess(guess, partial(self.correct, stage, guess is not None))

    def allocate(self, template):
        def vector():
            result = template.duplicate()
            self.vectors.append(result)
            return result
        self.diagonal = vector()
        self.diagonal.getArray()[:] = self.inv_diag
        self.basis = [vector() for _ in range(DEGREE)]
        self.directions = [vector() for _ in range(DEGREE)]
        self.images = [vector() for _ in range(DEGREE if self.fit_residual else DEGREE - 1)]

    def correct(self, stage, has_guess, matrix, rhs, x):
        if not self.vectors:
            self.allocate(rhs)
        residual = self.basis[0]
        if has_guess:
            matrix.mult(x, residual)
            residual.aypx(-1., rhs)
        else:
            rhs.copy(residual)
        for j, direction in enumerate(self.directions):
            direction.pointwiseMult(self.diagonal, self.basis[j])
            if j < len(self.images):
                matrix.mult(direction, self.images[j])
            if j + 1 < DEGREE:
                v = self.basis[j + 1]
                v.waxpy(-self.center, self.basis[j], self.images[j])
                v.scale((2. if j else 1.) / self.radius)
                if j:
                    v.axpy(-1., self.basis[j - 1])
        weights = self.coefficients[stage]
        if self.fit_residual:
            # The conventional control minimizes the full current residual in
            # precisely the three-dimensional space available to the ANN.
            others = [*self.images, residual]
            products = np.asarray([self.dot_products(im, others) for im in self.images])
            gram, target = products[:, :-1], products[:, -1]
            ridge = 1e-8 * max(float(np.trace(gram)), float(residual.dot(residual)), 1e-60)
            weights = np.linalg.solve(gram + ridge * np.eye(DEGREE), target + ridge * self.prior)
        x.maxpy(weights, self.directions)

    def dot_products(self, vector, others):
        if self.multi_dot:
            try:
                return vector.mDot(others)
            except NotImplementedError:  # petsc4py 3.15 in the local CPU image
                self.multi_dot = False
        return [vector.dot(other) for other in others]

    def close(self):
        for vector in self.vectors:
            vector.destroy()
        self.vectors.clear()

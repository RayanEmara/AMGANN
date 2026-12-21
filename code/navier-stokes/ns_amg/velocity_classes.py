"""Velocity warm-start correction with separate weights for the four Q2 DOF types."""
import numpy as np

from .velocity_polynomial import DEGREE, VelocityPolynomial


def dof_classes(d):
    basis = d.velocity
    classes = np.empty(basis.N, dtype=np.intp)
    classes[basis.nodal_dofs[0]] = 0
    vertices = basis.mesh.p[:, basis.mesh.facets]
    horizontal = vertices[1, 0] == vertices[1, 1]
    classes[basis.facet_dofs[0, horizontal]] = 1
    classes[basis.facet_dofs[0, ~horizontal]] = 2
    classes[basis.interior_dofs[0]] = 3
    return classes[d.free]


class ClassVelocityPolynomial(VelocityPolynomial):
    classes = 4

    def bind(self, d, role, matrix):
        super().bind(d, role, matrix)
        if role != "velocity":
            return None
        self.class_ids = dof_classes(d)
        if self.mode in ("collect", "sampled"):
            # Each block maps columns of one DOF class onto all training rows
            # or the 512 online rows. Compress columns absent from the sketch.
            rows = matrix if self.mode == "collect" else self.sample_matrix
            cols = np.unique(rows.indices)
            self.blocks = []
            for kind in range(self.classes):
                columns = cols[self.class_ids[cols] == kind]
                self.blocks.append((columns, rows[:, columns].tocsr()))
        else:
            # Every time step at a given startup stage uses identical coefficients.
            self.nodal_weights = [np.ascontiguousarray(w.reshape(DEGREE, self.classes)[:, self.class_ids])
                                  for w in self.coefficients]
        return None

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component == "p":
            return guess
        residual = rhs if guess is None else rhs - self.matrix @ guess
        directions = []
        current = residual
        for degree in range(DEGREE):
            direction = self.inv_diag * current
            directions.append(direction)
            if degree + 1 < DEGREE:
                mapped = (self.matrix @ direction - self.center * current) / self.radius
                nxt = mapped if degree == 0 else 2 * mapped - previous
                previous, current = current, nxt
        if self.mode in ("collect", "sampled"):
            sample = residual if self.mode == "collect" else residual[self.rows]
            scale = max(np.linalg.norm(sample), 1e-30)
            columns = [op @ direction[idx] for direction in directions for idx, op in self.blocks]
            images = np.column_stack(columns) / scale
            gram, target = images.T @ images, images.T @ (sample / scale)
            if self.mode == "collect":
                self.examples.append((self.features[stage], gram, target, self.prior, stage))
                return guess
            ridge = 1e-8 * max(1.0, np.trace(gram))
            fitted = np.linalg.solve(gram + ridge * np.eye(len(target)), target + ridge * self.prior)
            weights = fitted.reshape(DEGREE, self.classes)[:, self.class_ids]
        else:
            weights = self.nodal_weights[stage]
        correction = weights[0] * directions[0]
        for w, v in zip(weights[1:], directions[1:]):
            correction += w * v
        return correction if guess is None else guess + correction

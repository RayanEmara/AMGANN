"""One sparse local inverse correction to the warm Q2 velocity initial guess."""
from collections import defaultdict

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .velocity_classes import dof_classes
from .velocity_polynomial import VelocityPolynomial


OFFSETS = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])
# Share coefficients across axis reflections; retain horizontal/vertical variation.
GROUP = 3 * np.abs(OFFSETS[:, 0]) + np.abs(OFFSETS[:, 1])
GROUP_SUM = np.eye(9)[GROUP]
RIDGE = 1e-4


class Stencil:
    def __init__(self, d, matrix):
        if d.config.wall_grading:
            raise ValueError("This local inverse requires an ungraded Q2 square")
        cells = d.config.cells
        self.kind = dof_classes(d)
        n = len(self.kind)
        self.inv_diag = 1 / matrix.diagonal()
        xy = np.rint(d.velocity.doflocs[:, d.free] * (2 * cells)).astype(int)
        # Sentinel n means a zero Dirichlet value or an off-grid neighbor.
        grid = np.full((2 * cells + 5,) * 2, n, dtype=np.int32)
        grid[xy[0] + 2, xy[1] + 2] = np.arange(n)
        self.neighbors = grid[xy[0, :, None] + 2 + OFFSETS[:, 0],
                              xy[1, :, None] + 2 + OFFSETS[:, 1]]
        self.patch = np.empty((4, 9))
        for kind in range(4):
            rows = np.flatnonzero(self.kind == kind)
            center = rows[np.argmin(((xy[:, rows] - cells)**2).sum(axis=0))]
            nodes = self.neighbors[center]
            if n in nodes:
                raise ValueError("Need an interior 5x5 patch of each Q2 node type")
            # Ideal local Dirichlet response for the actual assembled operator.
            block = matrix[nodes][:, nodes].toarray()
            impulse = (nodes == center).astype(float)
            weights = solve(block, impulse, assume_a="pos") / self.inv_diag[nodes]
            self.patch[kind] = (weights @ GROUP_SUM) / GROUP_SUM.sum(axis=0)

    def assemble(self, coefficients, indices, indptr, valid):
        data = coefficients[self.kind[:, None], GROUP][valid] * self.inv_diag[indices]
        return csr_matrix((data, indices, indptr), shape=(len(self.kind),) * 2)

    def pattern(self):
        valid = self.neighbors < len(self.kind)
        indices = self.neighbors[valid]
        indptr = np.r_[0, np.cumsum(valid.sum(axis=1))].astype(np.int32)
        return indices, indptr, valid


def neural_inputs(diffusion, stage, kind):
    return np.r_[diffusion, np.eye(3)[stage], np.eye(4)[kind]]


def fit_model(examples, path):
    # Fit separate regularized empirical coefficients per diffusion, stage and
    # row type on converged training solves. Both learned arms use these labels.
    groups = defaultdict(list)
    for diffusion, stage, kind, gram, target, patch in examples:
        groups[(diffusion, stage, kind)].append((gram, target, patch))
    grid = np.array(sorted({key[0] for key in groups}))
    table = np.zeros((len(grid), 3, 4, 9))
    xs, ys = [], []
    for (diffusion, stage, kind), records in groups.items():
        g, target, prior = [np.mean(v, axis=0) for v in zip(*records)]
        strength = RIDGE * max(np.trace(g) / len(target), 1e-12)
        delta = solve(g + strength * np.eye(9), target - g @ prior, assume_a="pos")
        table[np.searchsorted(grid, diffusion), stage, kind] = delta
        xs.append(neural_inputs(diffusion, stage, kind))
        ys.append(delta)
    x, y = np.array(xs), np.array(ys)
    mean, scale = x.mean(0), x.std(0).clip(.1)
    x = (x - mean) / scale
    magnitude = np.sqrt(np.mean(y**2, axis=0)).clip(1e-4)
    y /= magnitude
    rng = np.random.default_rng(532)
    initial = [rng.normal(0., .15, (x.shape[1], 16)), np.zeros(16),
               rng.normal(0., .05, (16, 9)), np.zeros(9)]
    split = np.cumsum([a.size for a in initial[:-1]])

    def unpack(vector):
        return [v.reshape(a.shape) for v, a in zip(np.split(vector, split), initial)]

    def loss(vector):
        w1, b1, w2, b2 = unpack(vector)
        hidden = np.tanh(x @ w1 + b1)
        errors = hidden @ w2 + b2 - y
        dy = 2. * errors / errors.size
        dh = (dy @ w2.T) * (1. - hidden**2)
        grad = [x.T @ dh, dh.sum(axis=0), hidden.T @ dy, dy.sum(axis=0)]
        reg = 1e-5
        return np.mean(errors**2) + reg * (vector @ vector), np.concatenate([a.ravel() for a in grad]) + 2. * reg * vector

    fitted = minimize(loss, np.concatenate([a.ravel() for a in initial]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 500})
    if not np.isfinite(fitted.fun):
        raise RuntimeError("Nonfinite local inverse fit")
    w1, b1, w2, b2 = unpack(fitted.x)
    np.savez(path, grid=grid, table=table, mean=mean, scale=scale, magnitude=magnitude,
             w1=w1, b1=b1, w2=w2, b2=b2)


class VelocityStencil(VelocityPolynomial):
    def __init__(self, method, path=None):
        super().__init__("baseline")
        if method not in ("collect", "patch", "table", "ann"):
            raise ValueError(f"Unknown stencil {method}")
        self.method = method
        self.pending = {}
        if method in ("table", "ann"):
            keys = ("grid", "table") if method == "table" else ("mean", "scale", "magnitude", "w1", "b1", "w2", "b2")
            with np.load(path, allow_pickle=False) as archive:
                self.model = {k: archive[k] for k in keys}

    def bind(self, d, role, matrix):
        if role != "velocity":
            return None
        self.matrix = matrix
        stencil = Stencil(d, matrix)
        self.diffusion = np.log2(d.config.viscosity * d.config.dt * d.config.cells**2)
        if self.method == "collect":
            self.stencil = stencil
            rng = np.random.default_rng(382)
            self.rows = []
            for kind in range(4):
                indices = np.flatnonzero(stencil.kind == kind)
                self.rows.append(rng.choice(indices, min(256, len(indices)), replace=False))
            return None
        pattern = stencil.pattern()
        if self.method == "patch":
            self.operators = [stencil.assemble(stencil.patch, *pattern)] * 3
            return None
        self.operators = []
        for stage in range(3):
            coefficients = stencil.patch.copy()
            for kind in range(4):
                model = self.model
                if self.method == "table":
                    delta = model["table"][:, stage, kind]
                    grid = model["grid"]
                    adjustment = [np.interp(self.diffusion, grid, v) for v in delta.T]
                else:
                    x = neural_inputs(self.diffusion, stage, kind)
                    h = np.tanh(((x - model["mean"]) / model["scale"]) @ model["w1"] + model["b1"])
                    adjustment = (h @ model["w2"] + model["b2"]) * model["magnitude"]
                coefficients[kind] += adjustment
            self.operators.append(stencil.assemble(coefficients, *pattern))
        return None

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component == "p":
            return guess
        residual = rhs if guess is None else rhs - self.matrix @ guess
        if self.method == "collect":
            scaled = np.r_[self.stencil.inv_diag * residual, 0.]
            features = [scaled[self.stencil.neighbors[rows]] @ GROUP_SUM for rows in self.rows]
            self.pending[component] = (stage, guess, features)
            return guess
        correction = self.operators[stage] @ residual
        return correction if guess is None else guess + correction

    def observe(self, component, rhs, solution):
        if self.method == "collect" and component != "p":
            stage, guess, features = self.pending.pop(component)
            update = solution if guess is None else solution - guess
            for kind, (rows, design) in enumerate(zip(self.rows, features)):
                target = update[rows]
                scale = max(np.linalg.norm(target), 1e-12 * np.linalg.norm(solution[rows]), 1e-30)
                x = design / scale
                self.examples.append((self.diffusion, stage, kind, x.T @ x, x.T @ (target / scale),
                                      self.stencil.patch[kind]))
        super().observe(component, rhs, solution)

"""Polynomial corrections to an extrapolated velocity before the usual CG solve."""
from collections import deque

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import minimize


DEGREE = 3  # Three diagonally scaled Krylov vectors per velocity right-hand side.
MODES = ("baseline", "diagonal", "mass", "chebyshev", "constant", "ann", "table", "sampled")


def chebyshev_inverse(lo, hi):
    """Degree-(d-1) inverse polynomial with minimax residual on [lo, hi]."""
    center, radius = (lo + hi) / 2, (hi - lo) / 2
    nodes = np.cos(np.pi * (np.arange(DEGREE) + 0.5) / DEGREE)
    # At these roots the minimax residual is zero, so p(lambda)=1/lambda.
    return cheb.chebfit(nodes, 1 / (center + radius * nodes), DEGREE - 1)


def coefficient_table(features, grams, targets, stages, priors):
    # Use the same residual objective and three stages as the ANN. The table
    # is interpolated in log2(cell count) and log2(nu*dt), so physical cases
    # rather than their matrix entries determine the grid.
    grid_x = features[:, 0]
    grid_y = np.round(features[:, 1] - 2 * grid_x, 10)
    nx, ny = np.unique(grid_x), np.unique(grid_y)
    table = np.empty((len(nx), len(ny), 3, targets.shape[1]))
    for i, x in enumerate(nx):
        for j, y in enumerate(ny):
            for stage in range(3):
                rows = (grid_x == x) & (grid_y == y) & (stages == stage)
                if not rows.any():
                    raise ValueError("Coefficient interpolation requires a rectangular training grid")
                gram, target = grams[rows], targets[rows]
                prior = priors[rows][0]

                def loss(c):
                    product = gram @ c
                    energies = np.maximum((product - 2 * target) @ c + 1, 0) + 1e-5
                    return (np.log(energies).mean() + 2e-5 * np.sum((c - prior)**2),
                            np.mean(2 * (product - target) / energies[:, None], axis=0)
                            + 4e-5 * (c - prior))

                fitted = minimize(loss, prior, jac=True, method="L-BFGS-B")
                if not np.isfinite(fitted.fun):
                    raise ValueError("Nonfinite coefficient-table fit")
                table[i, j, stage] = fitted.x
    return {"grid_x": nx, "grid_y": ny, "table": table}


def interpolate(x, y, stage, model):
    def bracket(grid, value):
        if len(grid) == 1:
            return 0, 0, 0.0
        index = int(np.clip(np.searchsorted(grid, value) - 1, 0, len(grid) - 2))
        weight = np.clip((value - grid[index]) / (grid[index + 1] - grid[index]), 0, 1)
        return index, index + 1, weight

    i, k, a = bracket(model["grid_x"], x)
    j, l, b = bracket(model["grid_y"], y)
    table = model["table"][:, :, stage]
    return (1-a) * ((1-b) * table[i, j] + b * table[i, l]) + a * ((1-b) * table[k, j] + b * table[k, l])


def fit(examples, filename):
    """Minimize normalized residual squares of baseline training trajectories."""
    features, grams, targets, priors, stages = map(np.asarray, zip(*examples))
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    inputs = (features - mean) / scale
    # A train-only constant polynomial for each stage is a matched control.
    ridge = 1e-6
    outputs = targets.shape[1]
    constant = []
    for stage in range(3):
        rows = stages == stage
        constant.append(np.linalg.solve(grams[rows].mean(axis=0) + ridge * np.eye(outputs),
                                        targets[rows].mean(axis=0)))
    rng = np.random.default_rng(65)
    initial = [rng.normal(0, 0.2, (inputs.shape[1], 12)), np.zeros(12),
               rng.normal(0, 0.02, (12, outputs)), np.zeros(outputs)]
    ends = np.cumsum([a.size for a in initial[:-1]])

    def unpack(flat):
        return [v.reshape(a.shape) for a, v in zip(initial, np.split(flat, ends))]

    def loss(flat):
        w1, b1, w2, b2 = unpack(flat)
        hidden = np.tanh(inputs @ w1 + b1)
        weights = priors + hidden @ w2 + b2
        product = np.einsum("nij,nj->ni", grams, weights)
        energy = np.einsum("ni,ni->n", weights, product - 2 * targets) + 1
        floor = 1e-5
        score = np.mean(np.log(np.maximum(energy, 0) + floor))
        slope = (2 / len(weights)) * (product - targets) / (np.maximum(energy, 0)[:, None] + floor)
        hidden_grad = (slope @ w2.T) * (1 - hidden**2)
        grad = [inputs.T @ hidden_grad, hidden_grad.sum(0), hidden.T @ slope, slope.sum(0)]
        penalty = 2e-5
        return score + penalty * (flat @ flat), np.concatenate([a.ravel() for a in grad]) + 2 * penalty * flat

    result = minimize(loss, np.concatenate([a.ravel() for a in initial]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-9})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Nonfinite velocity polynomial fit")
    w1, b1, w2, b2 = unpack(result.x)
    np.savez(filename, mean=mean, scale=scale, w1=w1, b1=b1, w2=w2, b2=b2,
             constant=np.array(constant), **coefficient_table(features, grams, targets, stages, priors))


class VelocityPolynomial:
    classes = 1

    def __init__(self, mode, path=None):
        if mode not in MODES + ("collect",):
            raise ValueError(f"Unknown polynomial mode: {mode}")
        self.mode = mode
        self.history = {k: deque(maxlen=2) for k in ("u", "v", "p")}
        self.examples = []
        self.weights = {}
        keys = {"constant": ("constant",), "table": ("grid_x", "grid_y", "table"),
                "ann": ("mean", "scale", "w1", "b1", "w2", "b2")}
        if mode in keys:
            with np.load(path, allow_pickle=False) as data:
                self.weights = {k: data[k] for k in keys[mode]}

    def bind(self, discretization, role, matrix):
        """Attach to simulate as preconditioner_factory; keep the original AMG."""
        if role != "velocity" or self.mode == "baseline":
            return None
        self.matrix = matrix
        c = discretization.config
        self.inv_mass = c.dt / discretization.lump
        if self.mode == "mass":
            return None
        self.inv_diag = 1 / matrix.diagonal()
        if self.mode == "diagonal":
            return None
        # lambda_min(D^-1 A) >= min(M_ii / (dt D_ii)) since K is PSD.
        # Gershgorin on D^-1 A bounds lambda_max; A D^-1 is similar to D^-1 A.
        lo = float(np.min(self.inv_diag / self.inv_mass))
        hi = float(np.max(np.asarray(abs(matrix).sum(axis=1)).ravel() * self.inv_diag))
        self.center, self.radius = (lo + hi) / 2, (hi - lo) / 2
        self.prior = np.repeat(chebyshev_inverse(lo, hi), self.classes)
        if self.mode == "sampled":
            rng = np.random.default_rng(153)
            self.rows = np.sort(rng.choice(matrix.shape[0], min(512, matrix.shape[0]), replace=False))
            self.sample_matrix = matrix[self.rows]
        self.features, self.coefficients = [], []
        for stage in range(3):
            x = np.array([np.log2(c.cells), np.log2(c.dt * c.viscosity * c.cells**2),
                          np.log2(lo), float(stage == 0), float(stage == 1)])
            self.features.append(x)
            if self.mode == "ann":
                w = self.weights
                hidden = np.tanh(((x - w["mean"]) / w["scale"]) @ w["w1"] + w["b1"])
                coeff = self.prior + hidden @ w["w2"] + w["b2"]
            elif self.mode == "table":
                coeff = interpolate(x[0], x[1] - 2 * x[0], stage, self.weights)
            elif self.mode == "constant":
                coeff = self.weights["constant"][stage]
            else:
                coeff = self.prior
            self.coefficients.append(coeff)
        return None

    def extrapolate(self, component):
        history = self.history[component]
        stage = len(history)
        guess = None
        if stage == 1:
            guess = history[-1]
        elif stage == 2:
            guess = 2 * history[-1] - history[-2]
        return stage, guess

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component == "p" or self.mode == "baseline":
            return guess
        r = rhs if guess is None else rhs - self.matrix @ guess
        if self.mode in ("mass", "diagonal"):
            inverse = self.inv_mass if self.mode == "mass" else self.inv_diag
            correction = inverse * r
        else:
            # Chebyshev basis T_j((A D^-1 - center I)/radius) r. Applying a
            # degree-two inverse correction uses two extra sparse matvecs.
            previous, current = None, r
            weights = self.coefficients[stage]
            correction = weights[0] * r
            images, directions = [], []
            for j in range(DEGREE):
                if self.mode == "sampled":
                    directions.append(current)
                if j == DEGREE - 1 and self.mode not in ("collect", "sampled"):
                    break
                if j == DEGREE - 1 and self.mode == "sampled":
                    images.append(self.sample_matrix @ (self.inv_diag * current))
                    break
                image = self.matrix @ (self.inv_diag * current)
                if self.mode == "collect":
                    images.append(image)
                elif self.mode == "sampled":
                    images.append(image[self.rows])
                if j < DEGREE - 1:
                    mapped = (image - self.center * current) / self.radius
                    nxt = mapped if j == 0 else 2 * mapped - previous
                    if self.mode not in ("collect", "sampled"):
                        correction += weights[j + 1] * nxt
                    previous, current = current, nxt
            if self.mode == "collect":
                scale = max(np.linalg.norm(r), 1e-30)
                basis = np.column_stack(images) / scale
                self.examples.append((self.features[stage], basis.T @ basis, basis.T @ (r / scale),
                                      self.prior, stage))
                return guess
            if self.mode == "sampled":
                # With 512 rows, the final matrix-vector multiply need only
                # touch their stencils. Calibrate from the current RHS, using
                # the unchanged full-system CG convergence test afterwards.
                scale = max(np.linalg.norm(r[self.rows]), 1e-30)
                basis = np.column_stack(images) / scale
                gram = basis.T @ basis
                ridge = 1e-8 * max(1.0, np.trace(gram))
                weights = np.linalg.solve(gram + ridge * np.eye(DEGREE),
                                          basis.T @ (r[self.rows] / scale) + ridge * self.prior)
                correction = weights[0] * directions[0]
                for weight, direction in zip(weights[1:], directions[1:]):
                    correction += weight * direction
            correction *= self.inv_diag
        return correction if guess is None else guess + correction

    def observe(self, component, rhs, solution):
        self.history[component].append(solution)

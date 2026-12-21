"""Learn a Q2 velocity correction from solver-converged errors and an RHS sketch."""
import numpy as np
from scipy.optimize import minimize

from .velocity_classes import dof_classes
from .velocity_polynomial import DEGREE, VelocityPolynomial


def normalized(x, mean, scale):
    return np.clip((x - mean) / scale, -6, 6)


def fit(examples, path):
    x, grams, targets, priors = map(np.asarray, zip(*examples))
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-4)
    x = normalized(x, mean, scale)
    augmented = np.column_stack((x, np.ones(len(x))))
    # Normalize loss by the training error of the deterministic Chebyshev
    # correction; the floor prevents over-weighting solves already near tolerance.
    errors = 1 + np.einsum("ni,ni->n", priors, np.einsum("nij,nj->ni", grams, priors) - 2 * targets)
    factor = 1 / np.maximum(errors, 1e-3)
    grams = grams * factor[:, None, None]
    targets = targets * factor[:, None]
    target_delta = targets - np.einsum("nij,nj->ni", grams, priors)
    # The same scalar quadratic solution-error loss gives the ridge normal
    # equations and the nonlinear network's supervised objective.
    shape = (augmented.shape[1], DEGREE)
    gram = np.einsum("na,nb,nij->aibj", augmented, augmented, grams, optimize=True)
    gram = gram.reshape(np.prod(shape), np.prod(shape)) / len(x)
    linear = np.linalg.solve(gram + 0.002 * np.eye(len(gram)),
                             (augmented.T @ target_delta).ravel() / len(x)).reshape(shape)
    base = augmented @ linear
    rng = np.random.default_rng(408)
    hidden_size = 16
    initial = [rng.normal(0, 0.15, (x.shape[1], hidden_size)), np.zeros(hidden_size),
               rng.normal(0, 0.02, (hidden_size, DEGREE)), np.zeros(DEGREE)]
    ends = np.cumsum([a.size for a in initial[:-1]])

    def unpack(flat):
        return [p.reshape(a.shape) for a, p in zip(initial, np.split(flat, ends))]

    def loss(flat):
        w1, b1, w2, b2 = unpack(flat)
        hidden = np.tanh(x @ w1 + b1)
        delta = base + hidden @ w2 + b2
        product = np.einsum("nij,nj->ni", grams, delta)
        score = np.einsum("ni,ni->", delta, product - 2 * target_delta) / len(x)
        slope = 2 * (product - target_delta) / len(x)
        dhidden = (slope @ w2.T) * (1 - hidden**2)
        gradients = (x.T @ dhidden, dhidden.sum(0), hidden.T @ slope, slope.sum(0))
        return (score + 2e-5 * (flat @ flat),
                np.concatenate([a.ravel() for a in gradients]) + 4e-5 * flat)

    result = minimize(loss, np.concatenate([a.ravel() for a in initial]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 450, "ftol": 1e-10})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError("Nonfinite residual-conditioned fit")
    w1, b1, w2, b2 = unpack(result.x)
    np.savez(path, mean=mean, scale=scale, linear=linear, w1=w1, b1=b1, w2=w2, b2=b2)


class ResidualConditioned(VelocityPolynomial):
    """An online feature sketch is shared by the ANN and ridge control."""

    def __init__(self, mode, path=None):
        super().__init__("chebyshev")
        self.method = mode
        self.pending = {}
        if mode in ("error_ann", "error_ridge"):
            keys = ["mean", "scale", "linear"]
            if mode == "error_ann":
                keys.extend(("w1", "b1", "w2", "b2"))
            with np.load(path, allow_pickle=False) as weights:
                self.weights = {k: weights[k] for k in keys}
        elif mode not in ("collect", "collect_chebyshev"):
            raise ValueError(f"Unknown conditioned mode: {mode}")

    def bind(self, d, role, matrix):
        super().bind(d, role, matrix)
        if role != "velocity":
            return None
        self.ids = dof_classes(d)
        self.groups = [np.flatnonzero(self.ids == k) for k in range(4)]
        rng = np.random.default_rng(847)
        count = min(64, *(len(g) for g in self.groups))
        self.rows = np.stack([np.sort(rng.choice(g, count, replace=False)) for g in self.groups])
        self.classes_u = np.eye(4)
        self.classes_v = self.classes_u[[0, 2, 1, 3]]
        return None

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component == "p":
            return guess
        r = rhs if guess is None else rhs - self.matrix @ guess
        current = r
        directions = []
        for j in range(DEGREE):
            direction = self.inv_diag * current
            directions.append(direction)
            if j < DEGREE - 1:
                mapped = (self.matrix @ direction - self.center * current) / self.radius
                nxt = mapped if j == 0 else 2 * mapped - previous
                previous, current = current, nxt

        # All three vectors are already needed for the degree-two correction.
        # Sample only 64 entries per DOF class to characterize this RHS.
        sampled = np.stack([v[self.rows] for v in directions], axis=2)
        energy = np.maximum(np.sum(sampled[:, :, 0]**2, axis=1), 1e-60)
        moments = (sampled.transpose(0, 2, 1) @ sampled) / energy[:, None, None]
        relative = np.linalg.norm(r[self.rows]) / max(np.linalg.norm(rhs[self.rows]), 1e-30)
        geometry = np.tile(np.r_[self.features[stage], np.log10(max(relative, 1e-14))], (4, 1))
        kind = self.classes_u if component == "u" else self.classes_v
        x = np.column_stack((geometry, kind, np.log2(energy / energy.mean()),
                             moments[:, 0, 1], moments[:, 0, 2], moments[:, 1, 1],
                             moments[:, 1, 2], moments[:, 2, 2]))
        if self.method.startswith("collect"):
            self.pending[component] = (guess, directions, x)
            if self.method == "collect":
                return guess
            weights = np.tile(self.prior, (4, 1))
        else:
            w = self.weights
            z = normalized(x, w["mean"], w["scale"])
            weights = self.prior + z @ w["linear"][:-1] + w["linear"][-1]
            if self.method == "error_ann":
                weights += np.tanh(z @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]
        correction = weights[:, 0][self.ids] * directions[0]
        for j in range(1, DEGREE):
            correction += weights[:, j][self.ids] * directions[j]
        return correction if guess is None else guess + correction

    def observe(self, component, rhs, solution):
        super().observe(component, rhs, solution)
        if component not in self.pending:
            return
        # Offline labels use the actual converged velocity. The warm guess is
        # from this trajectory's own history and was fixed before its solve.
        guess, directions, x = self.pending.pop(component)
        error = solution if guess is None else solution - guess
        for k, idx in enumerate(self.groups):
            norm = np.linalg.norm(error[idx])
            if norm > 1e-20:
                basis = np.column_stack([v[idx] for v in directions]) / norm
                self.examples.append((x[k], basis.T @ basis, basis.T @ (error[idx] / norm), self.prior))

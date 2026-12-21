"""Transferred, reduced pressure corrections for the structured square mesh.

Only the numerical pressure RHS and converged pinned linear-system solutions
enter training. The network predicts coefficients and CG enforces accuracy.
"""
from collections import defaultdict, deque

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .temporal import TemporalGuess, candidates


def transfer(grids, cells):
    """Interpolate pinned pressure modes in logical tensor-grid coordinates."""
    source = np.linspace(0., 1., grids.shape[1])
    target = np.linspace(0., 1., cells + 1)
    cols = []
    for grid in grids:
        spline = RectBivariateSpline(source, source, grid)
        values = spline(target, target).ravel()
        cols.append(values[1:] - values[0])
    return np.asfortranarray(np.column_stack(cols))


def cosine_space(cells, rank):
    # The lowest nonconstant Neumann tensor modes ordered by Laplace eigenvalue.
    # Include complete modes independent of which numerical flow is benchmarked.
    indices = sorted(((i, j) for i in range(rank + 1) for j in range(rank + 1)
                      if i or j), key=lambda ij: (ij[0]**2 + ij[1]**2, ij))
    nodes = np.linspace(0., np.pi, cells + 1)
    return np.asfortranarray(np.column_stack([
        (np.cos(i * nodes)[:, None] * np.cos(j * nodes)[None, :] - 1.).ravel()[1:]
        for i, j in indices[:rank]]))


def extrapolate(history):
    if not history:
        return None
    if len(history) == 1:
        return history[0]
    return 2 * history[0] - history[1]


class Collector:
    """Converged pressure correction and its corresponding new right-hand side."""
    def __init__(self, origin="linear"):
        self.history = defaultdict(lambda: deque(maxlen=2))
        self.rhs = deque(maxlen=4)
        self.pressure = PressureOrigin(origin)
        self.examples = []

    def predict(self, component, rhs):
        if component == "p":
            return self.pressure.predict(rhs)
        return extrapolate(self.history[component])

    def observe(self, component, rhs, solution):
        if component == "p":
            previous = self.pressure.guess
            previous_rhs = self.pressure.combine(self.rhs)
            self.examples.append((rhs if previous_rhs is None else rhs - previous_rhs,
                                  solution if previous is None else solution - previous))
            self.rhs.appendleft(rhs)
            self.pressure.observe(rhs, solution)
        else:
            self.history[component].appendleft(solution)


class PressureOrigin:
    """A warm pressure predictor with identical coordinates for its RHS history."""
    def __init__(self, mode):
        if mode not in ("linear", "online"):
            raise ValueError(f"Unknown pressure base guess {mode}")
        self.mode = mode
        self.history, self.sketches = deque(maxlen=4), deque(maxlen=4)
        self.rows = None
        self.weights = None
        self.guess = None

    def combine(self, values):
        if not values:
            return None
        if self.mode == "linear":
            return extrapolate(values)
        guess = self.weights[0] * values[0]
        for weight, vector in zip(self.weights[1:], list(values)[1:]):
            guess += weight * vector
        return guess

    def predict(self, rhs):
        if self.mode == "online":
            if self.rows is None:
                rng = np.random.default_rng(329)
                self.rows = np.sort(rng.choice(rhs.size, min(256, rhs.size), replace=False))
            if self.history:
                guesses, _ = candidates(np.column_stack(self.sketches), rhs[self.rows], "p")
                self.weights = guesses[-1]
        self.guess = self.combine(self.history)
        return self.guess

    def observe(self, rhs, solution):
        self.history.appendleft(solution)
        if self.mode == "online":
            self.sketches.appendleft(rhs[self.rows])


def learned_basis(trajectories, rank, cells):
    snapshots = []
    for cfg, pairs in trajectories:
        grid = np.linspace(0., 1., cfg.cells + 1)
        target = np.linspace(0., 1., cells + 1)
        for _, dp in pairs:
            field = np.r_[0., dp].reshape(len(grid), len(grid))
            coarse = RectBivariateSpline(grid, grid, field)(target, target).ravel()
            coarse -= coarse[0]
            length = np.linalg.norm(coarse)
            if length > 1e-15:
                snapshots.append(coarse / length)
    left, sigmas, _ = np.linalg.svd(np.column_stack(snapshots), full_matrices=False)
    if rank > len(sigmas) or sigmas[rank - 1] < 1e-10 * sigmas[0]:
        raise ValueError("Requested pressure basis exceeds numerical snapshot rank")
    return (left[:, :rank].T * (cells + 1)).reshape(rank, cells + 1, cells + 1)


def inputs(h, cfg, step):
    size = max(np.linalg.norm(h), 1e-30)
    context = [np.log2(cfg.cells), np.log10(cfg.dt), np.log10(cfg.viscosity),
               np.log2(step + 1), np.log10(size)]
    return np.r_[h / size, context], size


def train_model(trajectories, path, rank=6, reference=24):
    grids = learned_basis(trajectories, rank, reference)
    features, targets = [], []
    for cfg, pairs in trajectories:
        modes = transfer(grids, cfg.cells)
        gram = cho_factor(modes.T @ modes)
        for step, (db, dp) in enumerate(pairs):
            x, size = inputs(modes.T @ db, cfg, step)
            # The target minimizes sampled pressure field error in the same space.
            targets.append(cho_solve(gram, modes.T @ dp) / size)
            features.append(x)
    features, targets = np.stack(features), np.stack(targets)
    h = features[:, :rank]
    target_scale = np.sqrt(np.mean(targets**2, axis=0)).clip(1e-10)
    y = targets / target_scale
    ridge = np.linalg.solve(h.T @ h + 0.01 * np.eye(rank), h.T @ y)
    residual = y - h @ ridge
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(0.1)
    x = (features - mean) / scale
    rng = np.random.default_rng(42)
    width = 12
    initial = [rng.normal(0., .1, (x.shape[1], width)), np.zeros(width),
               rng.normal(0., .01, (width, rank)), np.zeros(rank)]
    cuts = np.cumsum([a.size for a in initial[:-1]])

    def unpack(vector):
        return [val.reshape(a.shape) for val, a in zip(np.split(vector, cuts), initial)]

    def loss(vector):
        w1, b1, w2, b2 = unpack(vector)
        hidden = np.tanh(x @ w1 + b1)
        error = hidden @ w2 + b2 - residual
        doutput = 2. * error / error.size
        dhidden = (doutput @ w2.T) * (1. - hidden**2)
        grads = [x.T @ dhidden, dhidden.sum(axis=0), hidden.T @ doutput, doutput.sum(axis=0)]
        reg = 1e-4
        return (np.mean(error**2) + reg * (vector @ vector),
                np.concatenate([a.ravel() for a in grads]) + 2. * reg * vector)

    fit = minimize(loss, np.concatenate([a.ravel() for a in initial]), jac=True,
                   method="L-BFGS-B", options={"maxiter": 300})
    if not np.isfinite(fit.fun):
        raise RuntimeError("Nonfinite pressure coefficient fit")
    w1, b1, w2, b2 = unpack(fit.x)
    np.savez(path, grids=grids, mean=mean, scale=scale, target_scale=target_scale,
             ridge=ridge, w1=w1, b1=b1, w2=w2, b2=b2)


class PressureGuess:
    def __init__(self, method, cfg, rank, path, origin="linear"):
        self.method, self.cfg, self.rank = method, cfg, rank
        self.history = defaultdict(lambda: deque(maxlen=2))
        self.pressure = PressureOrigin(origin)
        self.projections = deque(maxlen=4)
        self.step = 0
        if method in ("online", "cubic"):
            self.temporal = TemporalGuess("projected" if method == "online" else "cubic")
        elif method == "cosine":
            self.modes = cosine_space(cfg.cells, rank)
        elif method in ("pod", "ridge", "ann"):
            with np.load(path, allow_pickle=False) as data:
                self.modes = transfer(data["grids"], cfg.cells)
                if method != "pod":
                    self.model = {key: data[key] for key in ("ridge", "target_scale")}
                if method == "ann":
                    self.model.update({key: data[key] for key in ("mean", "scale", "w1", "b1", "w2", "b2")})
        else:
            raise ValueError(f"Unknown pressure correction {method}")

    def selector(self, matrix, role, horizon):
        if role == "pressure" and self.method in ("cosine", "pod"):
            action = matrix @ self.modes
            self.transpose_action = np.ascontiguousarray(action.T)
            self.gram = cho_factor(self.modes.T @ action)
        return 0.5

    def predict(self, component, rhs):
        if component == "p" and self.method in ("online", "cubic"):
            return self.temporal.predict(component, rhs)
        if component != "p":
            return extrapolate(self.history[component])
        guess = self.pressure.predict(rhs)
        projected = self.modes.T @ rhs
        if self.method in ("cosine", "pod"):
            # Exact Galerkin correction of the actual initial residual in V.
            coarse = projected if guess is None else projected - self.transpose_action @ guess
            coefficients = cho_solve(self.gram, coarse)
        else:
            # Same data for ridge and the ANN. Prior solved RHS projections are
            # already available; CG's checked residual bounds this approximation.
            previous = self.pressure.combine(self.projections)
            coarse = projected if previous is None else projected - previous
            x, size = inputs(coarse, self.cfg, self.step)
            model = self.model
            coefficients = x[:self.rank] @ model["ridge"]
            if self.method == "ann":
                normalized = (x - model["mean"]) / model["scale"]
                coefficients += np.tanh(normalized @ model["w1"] + model["b1"]) @ model["w2"] + model["b2"]
            coefficients *= size * model["target_scale"]
            self.projections.appendleft(projected)
        correction = self.modes @ coefficients
        return correction if guess is None else correction + guess

    def observe(self, component, rhs, solution):
        if component == "p":
            self.step += 1
            if self.method in ("online", "cubic"):
                self.temporal.observe(component, rhs, solution)
            else:
                self.pressure.observe(rhs, solution)
        else:
            self.history[component].appendleft(solution)

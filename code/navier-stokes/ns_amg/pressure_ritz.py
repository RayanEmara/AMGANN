"""Learn a fixed-rank deflation space from the first two pressure PCG solves."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg

from .linear import AMGSolver
from .pressure_recycling import PressureRecycling


def balanced_action(base, modes, images, rhs):
    """Balanced SPD deflation when modes.T @ A @ modes is identity."""
    coarse = modes.T @ rhs
    fine = base @ (rhs - images @ coarse)
    return fine + modes @ (coarse - images.T @ fine)


def candidate_features(matrix, snapshot_r, snapshot_z, startup_rhs, config):
    # M^{-1}-orthonormalize the preconditioned residuals, exploiting
    # M^{-1} z = r from the unchanged SPD V-cycle, then perform Rayleigh-Ritz.
    r, z = map(np.column_stack, (snapshot_r, snapshot_z))
    scale = np.sqrt(np.sum(r * z, axis=0))
    if (scale <= 0).any():
        raise RuntimeError("Nonpositive V-cycle energy in Krylov snapshots")
    r, z = r / scale, z / scale
    mass = z.T @ r
    sigma, v = np.linalg.eigh((mass + mass.T) / 2)
    keep = sigma > 1e-9 * sigma[-1]
    whitening = v[:, keep] / np.sqrt(sigma[keep])
    basis = z @ whitening
    projected = basis.T @ (matrix @ basis)
    values, rotation = np.linalg.eigh((projected + projected.T) / 2)
    if values[0] <= 0:
        raise RuntimeError("Nonpositive pressure Ritz value")
    transform = (whitening @ rotation) / np.sqrt(values)
    modes = np.asfortranarray(z @ transform)
    images = np.asfortranarray(matrix @ modes)
    check = np.linalg.norm(modes.T @ images - np.eye(len(values)), ord=2)
    if not np.isfinite(check) or check > 1e-6:
        raise RuntimeError(f"Poorly conditioned Ritz basis: {check}")
    residuals = np.linalg.norm(images - (r @ transform) * values, axis=0)
    relative = residuals / np.maximum(np.linalg.norm(images, axis=0), 1e-30)
    amplitudes = np.abs(modes.T @ np.column_stack(startup_rhs))
    amplitudes /= np.maximum(np.linalg.norm(amplitudes, axis=0), 1e-30)
    features = np.column_stack((
        np.log2(values), np.log10(relative.clip(1e-12)),
        np.arange(len(values)) / max(1, len(values) - 1),
        np.log10(amplitudes.clip(1e-12)), np.log2(np.linalg.norm(modes, axis=0)),
        np.full(len(values), np.log2(config.cells)),
        np.full(len(values), np.log2(config.viscosity * config.dt * config.cells**2))))
    return modes, images, features


class RitzPressure(PressureRecycling):
    def __init__(self, mode, rank=4, model_path=None):
        super().__init__("fischer")
        self.mode, self.budget = mode, rank
        self.snapshot_r, self.snapshot_z, self.startup_rhs = [], [], []
        self.future = []
        self.active = None
        self.count = 0
        if mode in ("ridge", "ann"):
            keys = ["mean", "scale", "ridge"]
            if mode == "ann":
                keys.extend(("w1", "b1", "w2", "b2"))
            with np.load(model_path, allow_pickle=False) as data:
                self.model = {k: data[k] for k in keys}
        elif mode not in ("lowest", "collect"):
            raise ValueError(f"Unknown Ritz policy {mode}")

    def bind(self, d, role, matrix):
        super().bind(d, role, matrix)
        if role != "pressure":
            return None
        self.config = d.config
        self.base_solver = AMGSolver(matrix, theta=0.5, backend="pyamg", rtol=self.config.rtol)
        self.base_pc = self.base_solver.preconditioner

        def cycle(r):
            if self.active is not None:
                return balanced_action(self.base_pc, *self.active, r)
            z = self.base_pc @ r
            if self.count < 2:
                self.snapshot_r.append(r.copy())
                self.snapshot_z.append(z.copy())
            return z

        return LinearOperator(matrix.shape, matvec=cycle, dtype=float)

    def predict(self, component, rhs):
        guess = super().predict(component, rhs)
        if component == "p":
            if self.count < 2:
                self.startup_rhs.append(rhs.copy() if guess is None else rhs - self.matrix @ guess)
            elif self.mode == "collect":
                self.future.append((rhs.copy(), None if guess is None else guess.copy()))
        return guess

    def observe(self, component, rhs, solution):
        super().observe(component, rhs, solution)
        if component != "p":
            return
        self.count += 1
        if self.count != 2:
            return
        modes, images, features = candidate_features(self.matrix, self.snapshot_r, self.snapshot_z,
                                                    self.startup_rhs, self.config)
        self.snapshot_r.clear()
        self.snapshot_z.clear()
        if self.mode == "collect":
            self.candidates = modes, images, features
            return
        if self.mode == "lowest":
            indices = np.arange(min(self.budget, len(features)))
        else:
            w = self.model
            x = np.clip((features - w["mean"]) / w["scale"], -6, 6)
            scores = x @ w["ridge"][:-1] + w["ridge"][-1]
            if self.mode == "ann":
                scores += np.tanh(x @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]
            indices = np.argsort(-scores, kind="stable")[:self.budget]
        self.active = np.asfortranarray(modes[:, indices]), np.asfortranarray(images[:, indices])
        self.selected = indices.tolist()

    def training_labels(self):
        modes, images, features = self.candidates

        def iterations(pc):
            n = 0

            def count(_):
                nonlocal n
                n += 1

            for rhs, guess in self.future:
                _, info = cg(self.matrix, rhs, x0=guess, M=pc, rtol=self.config.rtol,
                             atol=1e-13, maxiter=1000, callback=count)
                if info:
                    raise RuntimeError(f"Pressure training replay failed with code {info}")
            return n

        base = iterations(self.base_pc)
        values = []
        for j in range(modes.shape[1]):
            q, aq = modes[:, j:j+1], images[:, j:j+1]
            operator = LinearOperator(self.matrix.shape,
                                      matvec=lambda r: balanced_action(self.base_pc, q, aq, r), dtype=float)
            values.append((base - iterations(operator)) / max(1, base))
        return features, np.asarray(values)


def train(groups, path):
    features = np.vstack([a for a, _ in groups])
    targets = np.concatenate([b - b.mean() for _, b in groups])
    mean, scale = features.mean(0), features.std(0).clip(.05)
    x = np.clip((features - mean) / scale, -6, 6)
    y = targets / max(np.std(targets), 1e-4)
    padded = np.column_stack((x, np.ones(len(x))))
    ridge = np.linalg.solve(padded.T @ padded + np.eye(padded.shape[1]), padded.T @ y)
    difference = y - padded @ ridge
    rng = np.random.default_rng(136)
    width = 8
    init = [rng.normal(0, .15, (x.shape[1], width)), np.zeros(width),
            rng.normal(0, .05, width), np.zeros(1)]
    cuts = np.cumsum([a.size for a in init[:-1]])

    def unpack(weights):
        return [p.reshape(a.shape) for p, a in zip(np.split(weights, cuts), init)]

    def loss(weights):
        w1, b1, w2, b2 = unpack(weights)
        h = np.tanh(x @ w1 + b1)
        errors = h @ w2 + b2 - difference
        slope = 2 * errors / len(errors)
        dh = (slope[:, None] * w2) * (1 - h*h)
        grads = (x.T @ dh, dh.sum(0), h.T @ slope, np.array([slope.sum()]))
        return np.mean(errors**2) + 0.003 * (weights @ weights), np.concatenate([g.ravel() for g in grads]) + .006 * weights

    result = minimize(loss, np.concatenate([a.ravel() for a in init]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 300, "ftol": 1e-9})
    if not np.isfinite(result.fun):
        raise RuntimeError("Ritz scoring model fit failed")
    w1, b1, w2, b2 = unpack(result.x)
    np.savez(path, mean=mean, scale=scale, ridge=ridge, w1=w1, b1=b1, w2=w2, b2=b2)

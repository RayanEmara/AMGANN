"""Training-only screen of residual-certified adaptive velocity polynomials."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.velocity_polynomial import VelocityPolynomial


DEGREES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
MODES = ("warm", "chebyshev", "table", "ann", "sampled")
SEED = 209


def configurations(sizes, viscosities, waves):
    return [Config(cells=n, viscosity=v, x_waves=x, y_waves=y, warm_start=True,
                   steps=12, dt=.00018) for n in sizes for v in viscosities for x, y in waves]


def analytic_coefficients(center, radius, degree):
    # Interpolate the exact inverse at the roots of the degree-k minimax residual.
    angle = np.pi * (np.arange(degree) + .5) / degree
    vals = 1 / (center + radius * np.cos(angle))
    coef = (2 / degree) * (np.cos(np.outer(np.arange(degree), angle)) @ vals)
    coef[0] *= .5
    return coef


def fit_delta(images, residual, prior):
    # Solve directly on the sketch, with analytical prior in near-null directions.
    # The columns and rhs share the same normalization by the input residual norm.
    scaled = max(np.linalg.norm(residual), 1e-150)
    delta = np.linalg.lstsq(images / scaled, (residual - images @ prior) / scaled,
                            rcond=1e-9)[0]
    return prior + delta


class Capture(VelocityPolynomial):
    def __init__(self):
        super().__init__("baseline")
        self.systems = []

    def bind(self, discretization, role, matrix):
        if role == "velocity":
            self.matrix = matrix
            self.inv = 1 / matrix.diagonal()
            lo = np.min(self.inv * discretization.lump / discretization.config.dt)
            hi = np.max(self.inv * np.asarray(abs(matrix).sum(axis=1)).ravel())
            self.center = (hi+lo)/2
            self.radius = (hi-lo)/2
            self.priors = {k: analytic_coefficients(self.center, self.radius, k) for k in DEGREES}
            self.rows = np.sort(np.random.default_rng(SEED).choice(
                len(self.inv), min(512, len(self.inv)), replace=False))

    def predict(self, component, rhs):
        stage, guess = self.extrapolate(component)
        if component != "p":
            self.systems.append((rhs.copy(), guess, stage))
        return guess


def collect(cfg):
    cap = Capture()
    report, _, _ = simulate(cfg, "pyamg", structured=True, guess_policy=cap, preconditioner_factory=cap.bind)
    return cap, report["linear"]["velocity"]


def sketch_features(cap, cfg, residual, rhs_norm, stage):
    v = residual[cap.rows]
    rms = max(np.linalg.norm(v) / np.sqrt(len(v)), 1e-150)
    return np.array([np.log2(cfg.cells), np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
                     np.log2(max(np.linalg.norm(residual)/rhs_norm, 1e-15)), stage == 0, stage == 1,
                     np.mean(np.abs(v))/rms, np.max(np.abs(v))/rms])


def basis(cap, residual):
    previous, current = None, residual
    for k in range(1, DEGREES[-1]+1):
        direction = cap.inv * current
        image = cap.matrix @ direction
        yield k, direction, image
        if k < DEGREES[-1]:
            mapped = (image - cap.center * current) / cap.radius
            previous, current = current, mapped if k == 1 else 2 * mapped - previous


def labels(cap, cfg):
    for rhs, guess, stage in cap.systems:
        r = rhs if guess is None else rhs - cap.matrix @ guess
        x = sketch_features(cap, cfg, r, np.linalg.norm(rhs), stage)
        columns, ys = [], {}
        for k, _, image in basis(cap, r):
            columns.append(image[cap.rows])
            if k in DEGREES:
                ys[k] = fit_delta(np.column_stack(columns), r[cap.rows], cap.priors[k]) - cap.priors[k]
        yield x, ys


class Predictor:
    """Matched train-only coefficient regressors, fitted on the opposite training waveform."""
    def __init__(self, examples):
        x = np.stack([e[0] for e in examples])
        self.mean, self.scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        self.x = (x - self.mean) / self.scale
        self.w = np.random.default_rng(SEED).normal(0, .3, (x.shape[1], 16))
        self.bias = np.random.default_rng(SEED+1).normal(0, .3, 16)
        design = self.hidden(self.x)
        self.ys = {k: np.stack([e[1][k] for e in examples]) for k in DEGREES}
        self.weights = {k: np.linalg.solve(design.T @ design + .01*np.eye(design.shape[1]), design.T @ y)
                        for k, y in self.ys.items()}

    def hidden(self, x):
        return np.column_stack((np.ones(len(x)), np.tanh(x @ self.w + self.bias)))

    def predict(self, mode, features):
        x = (features - self.mean) / self.scale
        if mode == "ann":
            h = self.hidden(x[None, :])[0]
            return {k: h @ self.weights[k] for k in DEGREES}
        dist = np.linalg.norm(self.x - x, axis=1)
        inds = np.argsort(dist, kind="stable")[:4]
        w = 1 / np.maximum(dist[inds], .001)**2
        return {k: np.average(self.ys[k][inds], axis=0, weights=w) for k in DEGREES}


def attempt(cap, cfg, system, mode, predictor):
    rhs, guess, stage = system
    norm_b = np.linalg.norm(rhs)
    tolerance = max(cfg.rtol * norm_b, 1e-13)
    r = rhs if guess is None else rhs - cap.matrix @ guess
    initial_cost = int(guess is not None)
    if np.linalg.norm(r) <= tolerance or mode == "warm":
        return 0, initial_cost, bool(np.linalg.norm(r) <= tolerance)
    if mode in ("ann", "table"):
        predicted = predictor.predict(mode, sketch_features(cap, cfg, r, norm_b, stage))
    extra = 0
    dirs, images = [], []
    for k, direction, image in basis(cap, r):
        dirs.append(direction)
        images.append(image)
        if k not in DEGREES:
            continue
        coefs = cap.priors[k]
        if mode == "sampled":
            cols = np.column_stack([a[cap.rows] for a in images])
            coefs = fit_delta(cols, r[cap.rows], coefs)
        elif mode in ("ann", "table"):
            coefs = coefs + predicted[k]
        # The recursively reconstructed residual only triggers verification.
        # Only the freshly recomputed b-Ax can discharge the original solve.
        cheap_residual = r.copy()
        for w, im in zip(coefs, images):
            cheap_residual -= w*im
        if np.linalg.norm(cheap_residual) <= tolerance*1.00001 or k == DEGREES[-1]:
            x = np.zeros_like(r) if guess is None else guess.copy()
            for w, d in zip(coefs, dirs):
                x += w*d
            extra += 1
            passed = np.linalg.norm(rhs - cap.matrix @ x) <= tolerance
            if passed or k == DEGREES[-1]:
                return k, initial_cost + k + extra, bool(passed)
    raise AssertionError("Missing terminal certificate")


def summarize(rows):
    keys = ("success", "matvecs", "attempt_seconds", "remaining")
    return {mode: {key: sum(row["modes"][mode][key] for row in rows) for key in keys} for mode in MODES}


def run(output):
    out = new_directory(output)
    waves = ((1, 1), (2, 1))
    configs = configurations((32, 68, 104), (.035, .25), waves)
    reserved = configurations((86, 126), (.055, .19), ((1, 2),))
    design = dict(training=[asdict(c) for c in configs], reserved=[asdict(c) for c in reserved], degrees=DEGREES,
                  arms=MODES, sketch_rows=512, seed=SEED,
                  protocol="Opposite-wave cross-fit on training meshes, same baseline trajectory for every policy. "
                           "Exact residual norm <= max(1e-13, rtol*norm(b)); every velocity system and initial residual check included. "
                           "Failure counts one required AMG-CG fallback. Work counts full polynomial matvecs and explicit certificates. "
                           "This screen times attempts only and does not run corrected trajectories. "
                           "Stop before independent tests if table or analytic meets/exceeds ANN certified coverage with no greater work.")
    write_json(out/"design.json", design)
    examples = {wave: [] for wave in waves}
    for c in configs:
        cap, _ = collect(c)
        examples[c.x_waves, c.y_waves].extend(labels(cap, c))
        print("labels", c.cells, c.viscosity, c.x_waves, flush=True)
    names = {wave: Predictor(examples[waves[1-index]]) for index, wave in enumerate(waves)}
    rows = []
    for i, c in enumerate(configs):
        cap, reference = collect(c)
        predictor = names[c.x_waves, c.y_waves]
        reports = {}
        for mode in np.random.default_rng(SEED+i).permutation(MODES):
            start = perf_counter()
            attempts = [attempt(cap, c, s, mode, predictor) for s in cap.systems]
            seconds = perf_counter() - start
            passed = sum(x[2] for x in attempts)
            reports[mode] = dict(success=passed, remaining=len(attempts)-passed, matvecs=sum(x[1] for x in attempts),
                                 reached_degrees=[x[0] for x in attempts], certified=[x[2] for x in attempts], attempt_seconds=seconds)
        rows.append(dict(config=asdict(c), modes=reports, original_velocity=reference))
        write_json(out/"training-screen.json", dict(cases=rows, totals=summarize(rows)))
        print("screen", c.cells, c.viscosity, c.x_waves, [(m,reports[m]["success"],reports[m]["matvecs"]) for m in MODES],flush=True)
    print(summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)

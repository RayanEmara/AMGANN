"""Fit threshold selectors from warm Q2/Q1 timing labels on the uniform square.

From the repository root:
    PYTHONPATH=code/navier-stokes .venv/bin/python code/navier-stokes/cluster/threshold_cost_model.py \
        data/navier-stokes/thresholds-38282/measurements data/navier-stokes/threshold-cost-fit

Use GeometrySelector(model_path, config) as the selector passed to simulate.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_selector import VelocitySelector, train
from ns_amg.fem import Config, Discretization
from ns_amg.pipeline import CANDIDATES, new_directory, write_json


ROLES = ("velocity", "pressure")
BASE = CANDIDATES.index(0.5)
# Gaussian unit widths in octaves of mesh resolution and diffusion number.
BANDWIDTHS = ((1, 1), (2, 2), (4, 2), (4, 4))
MODES = ("fixed", "constant", "size_rule", "diffusion_rule", "old_ann", "stencil_ann", "rbf", "best_measured")


def geometry(cells, viscosity, dt, role):
    # nu*dt/h^2 controls the balance of mass and diffusion on the velocity grid.
    # The pressure operator on this square depends on resolution alone.
    log_diffusion = np.log2(viscosity * dt * cells**2) if role == "velocity" else 0.0
    return np.array([np.log2(cells), log_diffusion])


def activations(x, centers, widths):
    distance = (x[..., None, :] - centers) / widths
    return np.exp(-0.5 * np.sum(distance**2, axis=-1))


def fit_rbf(x, costs, widths):
    # Ridge regularization shrinks predictions for sparsely sampled regimes
    # towards the training average. Each output predicts a measured cost ratio.
    offset = costs.mean(axis=0)
    hidden = activations(x, x, widths)
    weights = np.linalg.solve(hidden.T @ hidden + 0.25 * np.eye(len(x)),
                              hidden.T @ (costs - offset))
    return {"centers": x, "widths": np.asarray(widths), "weights": weights, "offset": offset}


def predict(x, model):
    return (activations(x, model["centers"], model["widths"]) @ model["weights"]
            + model["offset"]).argmin(axis=-1)


def tune(x, costs, meshes):
    # Inner leave-one-mesh-out uses only the current training partition.
    errors = []
    for widths in BANDWIDTHS:
        losses = []
        for mesh in np.unique(meshes):
            keep = meshes != mesh
            model = fit_rbf(x[keep], costs[keep], widths)
            chosen = predict(x[~keep], model)
            losses.append(costs[~keep][np.arange(len(chosen)), chosen].mean())
        errors.append(np.mean(losses))
    return fit_rbf(x, costs, BANDWIDTHS[int(np.argmin(errors))])


def split_rule(x, costs):
    """Fit a single decision split and a threshold for each side."""
    values = np.unique(x)
    chosen = int(costs.mean(axis=0).argmin())
    best_loss = costs[:, chosen].mean()
    rule = (0.0, chosen, chosen)
    for cut in (values[:-1] + values[1:]) / 2:
        left = x <= cut
        lo, hi = int(costs[left].mean(axis=0).argmin()), int(costs[~left].mean(axis=0).argmin())
        loss = (costs[left, lo].sum() + costs[~left, hi].sum()) / len(x)
        if loss < best_loss:
            best_loss, rule = loss, (cut, lo, hi)
    return np.asarray(rule)


def decisions(x, model, mode):
    if mode == "rbf":
        return predict(x, model)
    if mode == "constant":
        return np.full(x.shape[:-1], int(model["constant"]))
    feature = {"size_rule": 0, "diffusion_rule": 1}[mode]
    cut, lo, hi = model[mode]
    return np.where(x[..., feature] <= cut, int(lo), int(hi))


def fit_role(rows):
    cfgs = [r["config"] for r in rows]
    x = np.asarray([geometry(c["cells"], c["viscosity"], c["dt"], r["role"])
                    for c, r in zip(cfgs, rows)])
    costs = np.asarray([r["cost_ratio"] for r in rows])
    meshes = np.asarray([c["cells"] for c in cfgs])
    if len(np.unique(meshes)) < 2:
        raise ValueError("Bandwidth selection requires two or more training meshes per role")
    model = tune(x, costs, meshes)
    model["constant"] = np.asarray(costs.mean(axis=0).argmin())
    model["size_rule"] = split_rule(x[:, 0], costs)
    model["diffusion_rule"] = split_rule(x[:, 1], costs)
    return model


def stencil_counts():
    # On the uniform square, each row type belongs to a corner, a line, or
    # the interior. Its multiplicity is a quadratic polynomial in cells.
    # Derive the coefficients from FEM operators rather than storing a second
    # handwritten stencil. Grids 6..8 are large enough for disjoint boundaries.
    tables, samples = {}, {role: [] for role in ROLES}
    sizes = np.arange(6, 9)
    for cells in sizes:
        d = Discretization(Config(cells=int(cells), dt=1, viscosity=1))
        for role, matrix in (("velocity", d.predictor), ("pressure", d.pressure_matrix)):
            diag = matrix.diagonal()
            offdiag = np.asarray(abs(matrix).sum(axis=1)).ravel() - diag
            if role == "velocity":
                # Velocity A = M_lumped/dt + nu K; only M scales with h^2.
                rows = np.column_stack((d.lump * cells**2, diag - d.lump, offdiag))
            else:
                rows = (offdiag / diag)[:, None]
            categories, counts = np.unique(np.round(rows, decimals=10), axis=0, return_counts=True)
            key = role + "_categories"
            if key in tables:
                np.testing.assert_array_equal(categories, tables[key])
            tables[key] = categories
            samples[role].append(counts)
    for role in ROLES:
        tables[role + "_counts"] = np.linalg.solve(np.vander(sizes, 3), samples[role])
    return tables


def stencil_features(cells, viscosity, dt, role, tables):
    if cells < 6:
        raise ValueError("Boundary row classes apply to uniform meshes of six or more cells per side")
    categories = tables[role + "_categories"]
    counts = np.rint(np.array([cells**2, cells, 1]) @ tables[role + "_counts"])
    if role == "velocity":
        mass, stiffness, offdiag = categories.T
        diff = viscosity * dt * cells**2
        ratios = diff * offdiag / (mass + diff * stiffness)
    else:
        ratios = categories[:, 0]
    return np.array([np.log2(counts.sum()), np.average(ratios, weights=counts),
                     ratios.max(), float(role == "pressure")], dtype=np.float32)


def stencil_scores(x, model):
    hidden = np.tanh(((x - model["mean"]) / model["scale"]) @ model["w1"].T + model["b1"])
    return hidden @ model["w2"].T + model["b2"]


class GeometrySelector:
    """Constant-work inference for the uniform square and 24-step training horizon."""

    def __init__(self, path, config, mode="stencil_ann"):
        if getattr(config, "wall_grading", 0.0):
            raise ValueError("This selector requires a uniform Q2/Q1 mesh")
        if config.steps != 24 or not config.warm_start:
            raise ValueError("This selector was fitted on warm 24-step runs")
        if mode not in ("stencil_ann", "rbf", "constant", "size_rule", "diffusion_rule"):
            raise ValueError(f"Unknown geometry selector mode: {mode}")
        self.config = config
        self.choice = {}
        with np.load(path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["thresholds"], CANDIDATES):
                raise ValueError("Model thresholds differ from the benchmark")
            if mode == "stencil_ann":
                network = {k: arrays[k] for k in ("w1", "w2", "b1", "b2", "mean", "scale")}
            for role in ROLES:
                if mode == "stencil_ann":
                    x = stencil_features(config.cells, config.viscosity, config.dt, role, arrays)
                    choice = stencil_scores(x, network).argmin()
                else:
                    keys = ("centers", "widths", "weights", "offset") if mode == "rbf" else (mode,)
                    model = {k: arrays[role + "_" + k] for k in keys}
                    x = geometry(config.cells, config.viscosity, config.dt, role)
                    choice = decisions(x, model, mode)
                self.choice[role] = CANDIDATES[int(choice)]

    def __call__(self, matrix, role, horizon):
        cells = self.config.cells
        unknowns = (2 * cells - 1)**2 if role == "velocity" else (cells + 1)**2 - 1
        solves = 2 * self.config.steps if role == "velocity" else self.config.steps + 1
        if matrix.shape != (unknowns, unknowns) or horizon != solves:
            raise ValueError("Unexpected matrix size or horizon for the configured uniform Q2/Q1 case")
        return self.choice[role]


def cross_validate(rows, tables):
    predictions = []
    with TemporaryDirectory() as workdir:
        for mesh in sorted({r["config"]["cells"] for r in rows}):
            fit = [r for r in rows if r["config"]["cells"] != mesh]
            legacy = VelocitySelector(train(fit, Path(workdir)))
            models = {role: fit_role([r for r in fit if r["role"] == role]) for role in ROLES}
            for r in rows:
                c, role = r["config"], r["role"]
                if c["cells"] != mesh:
                    continue
                x = geometry(mesh, c["viscosity"], c["dt"], role)
                costs = np.asarray(r["cost_ratio"])
                picks = {m: int(decisions(x, models[role], m))
                         for m in ("rbf", "constant", "size_rule", "diffusion_rule")}
                quick = stencil_features(mesh, c["viscosity"], c["dt"], role, tables)
                np.testing.assert_allclose(quick, r["features"], rtol=2e-6, atol=1e-8)
                picks.update(fixed=BASE, old_ann=int(legacy.scores(np.asarray(r["features"], dtype=np.float32)).argmin()),
                             stencil_ann=int(stencil_scores(quick, legacy.weights).argmin()),
                             best_measured=int(costs.argmin()))
                predictions.append({"config": c, "role": role,
                                    "theta": {m: CANDIDATES[i] for m, i in picks.items()},
                                    "ratio": {m: float(costs[i]) for m, i in picks.items()}})
    return predictions


def main(source, output):
    design = json.loads((source / "design.json").read_text())
    rows = json.loads((source / "labels.json").read_text())
    if design["candidates"] != CANDIDATES or not rows:
        raise ValueError("Expected the five AMG thresholds and a nonempty training set")
    for r in rows:
        c = r["config"]
        costs = np.array(r["cost_ratio"])
        if (r["split"] != "train" or c["cells"] in design["test_meshes"] or not c["warm_start"]
                or c["steps"] != 24 or c.get("wall_grading", 0.0) or r["role"] not in ROLES or costs.shape != (len(CANDIDATES),)
                or not np.isfinite(costs).all() or not (costs > 0).all() or costs[BASE] != 1):
            raise ValueError("Incompatible or held-out label found")
    out = new_directory(output)
    tables = stencil_counts()
    predictions = cross_validate(rows, tables)
    means = {role: {m: float(np.mean([p["ratio"][m] for p in predictions if p["role"] == role]))
                    for m in MODES} for role in ROLES}
    write_json(out / "validation.json", {"mean_replay_time_ratios": means, "held_out_rows": predictions})
    arrays = {"thresholds": CANDIDATES, **tables}
    with TemporaryDirectory() as workdir:
        path = train(rows, Path(workdir))
        with np.load(path, allow_pickle=False) as model:
            arrays.update({k: model[k] for k in model.files})
    for role in ROLES:
        model = fit_role([r for r in rows if r["role"] == role])
        arrays.update({role + "_" + k: v for k, v in model.items()})
    np.savez(out / "geometry-thresholds.npz", **arrays)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.training_directory, args.output)

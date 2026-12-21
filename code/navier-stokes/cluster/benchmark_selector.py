"""Measure a sixth velocity choice, fit its selector, and run a fresh three-way comparison."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from ns_amg.fem import Config, simulate
from ns_amg.linear import AMGSolver, SolverChoice
from ns_amg.pipeline import CANDIDATES, new_directory, write_json


def features(matrix):
    diag = np.abs(matrix.diagonal())
    offdiag = np.asarray(np.abs(matrix).sum(axis=1)).ravel() - diag
    ratio = offdiag / diag
    return np.array([np.log2(matrix.shape[0]), np.mean(ratio), np.max(ratio)], dtype=np.float32)


def labels(dataset, output):
    metadata = json.loads((dataset / "metadata.json").read_text())
    if metadata["backend"] != "petsc-cuda" or metadata["candidates"] != CANDIDATES:
        raise ValueError("Expected the five original CUDA thresholds")
    records = []
    for g in metadata["groups"]:
        if g["role"] != "velocity":
            continue
        matrix = load_npz(dataset / (g["id"] + ".matrix.npz"))
        with np.load(dataset / (g["id"] + ".rhs.npz")) as f:
            rhs_set = f["rhs"]
        def measure(pc):
            solver = AMGSolver(matrix, 0.5, "petsc-cuda", g["config"]["rtol"], preconditioner=pc)
            try:
                for rhs in rhs_set:
                    solver.solve(rhs)
                summary = solver.summary()
                return summary["setup_seconds"] + summary["solve_seconds"]
            finally:
                solver.close()
        times = {"hypre": [], "jacobi": []}
        for rep in range(4):
            for pc in (("hypre", "jacobi") if rep % 2 == 0 else ("jacobi", "hypre")):
                value = measure(pc)
                if rep:  # first pair warms both paths
                    times[pc].append(value)
        costs = np.array(g["median_cost_seconds"])
        normalized = list(costs / costs[CANDIDATES.index(0.5)])
        normalized.append(np.median(times["jacobi"]) / np.median(times["hypre"]))
        records.append({"id": g["id"], "split": g["split"], "features": features(matrix).tolist(),
                        "cost_ratio": normalized, "paired_seconds": times})
        write_json(output / "labels.json", records)
        print(g["id"], "Jacobi/baseline", normalized[-1], flush=True)
    return records


class VelocitySelector:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.weights = {k: f[k] for k in f.files}
        self.choice = None

    def scores(self, x):
        w = self.weights
        z = (x - w["mean"]) / w["scale"]
        return np.tanh(z @ w["w1"].T + w["b1"]) @ w["w2"].T + w["b2"]

    def __call__(self, matrix, role, horizon):
        if role == "pressure":
            return 0.5
        score = self.scores(features(matrix))
        i = int(np.argmin(score))
        # Stay at the baseline unless the predicted cost beats it by at least 2%.
        if score[i] - score[CANDIDATES.index(0.5)] >= np.log(0.98):
            i = CANDIDATES.index(0.5)
        self.choice = SolverChoice("jacobi") if i == len(CANDIDATES) else SolverChoice(theta=CANDIDATES[i])
        return self.choice


def train(records, output, filename="velocity-selector.npz", *, hidden=8, seed=7):
    import torch
    from torch import nn
    if hidden < 1:
        raise ValueError("Hidden layer width must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x = np.array([r["features"] for r in records], dtype=np.float32)
    y = np.log(np.array([r["cost_ratio"] for r in records], dtype=np.float32))
    fit = np.array([r["split"] == "train" for r in records])
    mean, scale = x[fit].mean(axis=0), np.maximum(x[fit].std(axis=0), 1e-6)
    inputs, targets = torch.from_numpy((x - mean) / scale), torch.from_numpy(y)
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    # Fixed training schedule. Neither validation nor the final case sets model parameters.
    for _ in range(300):
        opt.zero_grad()
        loss = nn.functional.smooth_l1_loss(model(inputs[fit]), targets[fit])
        loss.backward()
        opt.step()
    path = output / filename
    w1, b1, w2, b2 = [p.detach().numpy() for p in model.parameters()]
    np.savez(path, w1=w1, b1=b1, w2=w2, b2=b2, mean=mean, scale=scale)
    selector = VelocitySelector(path)
    np.testing.assert_allclose(selector.scores(x), model(inputs).detach().numpy(), atol=2e-6)
    return path


def benchmark(path, output, viscosity):
    config = Config(cells=104, dt=0.0003, viscosity=viscosity, steps=24)
    def run(mode):
        start = perf_counter()
        selector = None
        if mode == "ann":
            selector = VelocitySelector(path)
        elif mode == "static":
            selector = lambda matrix, role, horizon: SolverChoice("jacobi") if role == "velocity" else 0.5
        report, fields, _ = simulate(config, "petsc-cuda", selector)
        elapsed = perf_counter() - start
        return {"seconds": elapsed, "report": report}, fields
    modes = ("baseline", "static", "ann")
    for mode in modes:
        run(mode)
    orders = list(itertools.permutations(modes))
    np.random.default_rng(7).shuffle(orders)
    rounds = []
    for order in orders:
        runs, fields = {}, {}
        for mode in order:
            runs[mode], fields[mode] = run(mode)
        for mode in ("static", "ann"):
            diffs = {k: float(np.max(np.abs(fields[mode][k] - fields["baseline"][k]))) for k in ("u", "v", "p")}
            if max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
                raise RuntimeError(f"Field mismatch: {diffs}")
            runs[mode]["differences"] = diffs
        rounds.append({"order": order, "runs": runs})
        write_json(output / f"comparison-104-nu{viscosity:g}.json", rounds)
        print("paired", len(rounds), {m: runs[m]["seconds"] for m in modes}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Full CUDA dataset with saved matrices and right-hand sides")
    source.add_argument("--model", type=Path, help="Reuse frozen weights and skip label collection and training")
    parser.add_argument("--viscosities", type=float, nargs="+", default=[0.05])
    args = parser.parse_args()
    out = new_directory(args.output)
    model_path = args.model or train(labels(args.dataset, out), out)
    for viscosity in args.viscosities:
        benchmark(model_path, out, viscosity)

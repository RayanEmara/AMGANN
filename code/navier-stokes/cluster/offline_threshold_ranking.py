"""Train threshold selectors locally and score mesh-held-out archived GPU replays."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import ROLES, THETAS, features, fit_controls
from benchmark_selector import VelocitySelector, train
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, write_json


BASE = THETAS.index(.5)
METHODS = ("fixed", "rule", "cost_mlp", "rank_mlp")
PROTOCOL = {
    "fold": "Leave one entire training mesh size out; both roles and all configurations held together.",
    "actions": THETAS,
    "primary": "Equal-weight arithmetic mean of realized role replay cost / baseline replay cost.",
    "secondary": "Median role ratio; paired geometric ratio; pooled two-role replay cost per configuration.",
    "cost_mlp": "Original train() architecture, features, seed 7, and 300 Adam updates.",
    "rank_mlp": {"architecture": "4 inputs, 8 tanh units, six threshold scores; role-specific training-only log-cost prior",
                 "prior_pseudo_rows": 4, "label_temperature": .04, "pair_weight_cap": 5.,
                 "objective": "Cost-gap-weighted soft pairwise cross entropy and log-cost correction shrinkage.",
                 "weight_decay": .001, "correction_penalty": .1, "lr": .01,
                 "epochs": 250, "seed": 307},
    "rule": "Original one-split rule independently fitted per role on every training fold.",
    "test_files": "No cluster held-out timing records are read."}


def read_training(source):
    split = json.loads((source / "split.json").read_text())
    design = json.loads((source / "design.json").read_text())
    if split["backend"] != "petsc-cuda" or design["thetas"] != list(THETAS):
        raise ValueError("Expected the graded GPU threshold experiment")
    sizes = sorted(split["train_sizes"])
    raw = (source / "labels.json").read_bytes()
    rows = json.loads(raw)
    seen = set()
    for row in rows:
        cfg = Config(**row["config"])
        role = row["role"]
        if (cfg.cells not in sizes or row["split"] != "train" or role not in ROLES or not cfg.warm_start
                or not np.allclose(row["features"], features(cfg, role))):
            raise ValueError("Incompatible training label")
        key = cfg, role
        if key in seen:
            raise ValueError("Duplicate training row")
        seen.add(key)
        times = np.asarray(row["seconds"], dtype=float)
        if (row["failures"] or times.shape != (len(THETAS), 3) or
                not np.isfinite(times).all() or (times <= 0).any()):
            raise ValueError("Expected three positive completed replays per action")
        medians = np.median(times, axis=1)
        np.testing.assert_allclose(row["cost_ratio"], medians / medians[BASE])
    if any((cfg, other) not in seen for cfg, _ in seen for other in ROLES):
        raise ValueError("Expected paired pressure and velocity training labels")
    return rows, sizes, hashlib.sha256(raw).hexdigest()


def fit_rank(rows, path):
    import torch
    from torch import nn

    spec = PROTOCOL["rank_mlp"]
    torch.set_num_threads(1)
    torch.manual_seed(spec["seed"])
    x = np.array([r["features"] for r in rows], dtype=np.float32)
    log_cost = np.log(np.array([r["cost_ratio"] for r in rows], dtype=np.float32))
    roles = np.array([ROLES.index(r["role"]) for r in rows])
    mean, scale = x.mean(0), x.std(0).clip(1e-6)
    prior = []
    for role in range(len(ROLES)):
        local = log_cost[roles == role]
        pseudo = spec["prior_pseudo_rows"]
        prior.append((local.sum(axis=0) + pseudo * log_cost.mean(axis=0)) / (len(local) + pseudo))
    prior = np.stack(prior)
    prior_rows = torch.from_numpy(prior[roles])
    inputs = torch.from_numpy((x - mean) / scale)
    left, right = np.triu_indices(len(THETAS), k=1)
    gaps = torch.from_numpy(log_cost[:, left] - log_cost[:, right])
    temperature = spec["label_temperature"]
    targets = torch.sigmoid(gaps / temperature)
    weights = (gaps.abs() / temperature).clamp(max=spec["pair_weight_cap"])
    net = nn.Sequential(nn.Linear(x.shape[1], 8), nn.Tanh(), nn.Linear(8, len(THETAS)))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.Adam(net.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    for _ in range(spec["epochs"]):
        opt.zero_grad()
        delta = net(inputs)
        scores = prior_rows + delta
        logits = (scores[:, left] - scores[:, right]) / temperature
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, weight=weights)
        (loss + spec["correction_penalty"] * delta.square().mean()).backward()
        opt.step()
    w1, b1, w2, b2 = [p.detach().numpy() for p in net.parameters()]
    np.savez(path, mean=mean, scale=scale, prior=prior, w1=w1, b1=b1, w2=w2, b2=b2)
    with np.load(path) as data:
        for i, row in enumerate(rows):
            np.testing.assert_allclose(rank_scores(data, row), (prior_rows + net(inputs))[i].detach().numpy(), atol=2e-6)


def rank_scores(model, row):
    x = (np.asarray(row["features"], dtype=np.float32) - model["mean"]) / model["scale"]
    return (model["prior"][ROLES.index(row["role"])]
            + np.tanh(x @ model["w1"].T + model["b1"]) @ model["w2"].T + model["b2"])


def fit_and_choose(training, held, folder):
    folder.mkdir()
    cost = VelocitySelector(train(training, folder, "cost.npz"))
    fit_rank(training, folder / "rank.npz")
    controls = fit_controls(training)
    write_json(folder / "rule.json", controls)
    predictions = []
    with np.load(folder / "rank.npz") as rank:
        for row in held:
            x = np.asarray(row["features"], dtype=np.float32)
            col, cut, low, high = controls[row["role"]]["rule"]
            choices = dict(fixed=BASE, rule=low if row["features"][col] <= cut else high,
                           cost_mlp=int(cost.scores(x).argmin()),
                           rank_mlp=int(rank_scores(rank, row).argmin()))
            times = np.median(row["seconds"], axis=1)
            predictions.append({"config": row["config"], "role": row["role"],
                                "threshold": {m: THETAS[i] for m, i in choices.items()},
                                "replay_seconds": {m: float(times[i]) for m, i in choices.items()}})
    return predictions


def summarize(rows):
    summary = {}
    cases = {}
    for row in rows:
        case = json.dumps(row["config"], sort_keys=True)
        times = cases.setdefault(case, {m: 0. for m in METHODS})
        for m in METHODS:
            times[m] += row["replay_seconds"][m]
    for mode in METHODS:
        stats = {}
        for control in ("fixed", "rule"):
            ratios = np.array([r["replay_seconds"][mode] / r["replay_seconds"][control] for r in rows])
            totals = np.array([r[mode] / r[control] for r in cases.values()])
            same = sum(r["threshold"][mode] == r["threshold"][control] for r in rows)
            stats[control] = {"mean_ratio": float(ratios.mean()), "median_ratio": float(np.median(ratios)),
                              "geom_ratio": float(np.exp(np.log(ratios).mean())),
                              "different_actions": len(rows) - same, "fraction_different_actions": 1 - same / len(rows),
                              "faster_rows": int((ratios < 1).sum()), "tied_rows": int((ratios == 1).sum()),
                              "slower_rows": int((ratios > 1).sum()), "mean_pooled_case_ratio": float(totals.mean())}
        summary[mode] = {"comparisons": stats, "threshold_counts": dict(Counter(str(r["threshold"][mode]) for r in rows))}
    return summary


def main(source, output):
    out = new_directory(output)
    rows, sizes, digest = read_training(source)
    write_json(out / "protocol.json", {**PROTOCOL, "source": str(source.resolve()), "labels_sha256": digest,
                                       "rows": len(rows), "train_meshes": sizes})
    start = perf_counter()
    held = []
    for mesh in sizes:
        training = [r for r in rows if r["config"]["cells"] != mesh]
        fold = [r for r in rows if r["config"]["cells"] == mesh]
        held.extend(fit_and_choose(training, fold, out / f"excluded-{mesh}"))
    write_json(out / "held-out-choices.json", held)
    result = {"all_meshes": summarize(held), "by_mesh": {str(s): summarize([r for r in held if r["config"]["cells"] == s]) for s in sizes}}
    fit_and_choose(rows, [], out / "all-training")
    result["local_fit_and_scoring_seconds"] = perf_counter() - start
    write_json(out / "results.json", result)
    for m, r in result["all_meshes"].items():
        print(m, {k: round(v["mean_ratio"], 5) for k, v in r["comparisons"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.source, args.output)

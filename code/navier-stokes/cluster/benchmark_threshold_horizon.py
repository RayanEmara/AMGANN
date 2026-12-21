"""Measure the setup/solve tradeoff of threshold-only AMG on real trajectory prefixes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import fit_controls
from benchmark_warped_thresholds import BASE, ROLES, THRESHOLDS, save, simulate_case
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions
from ns_amg.warped_mesh import graph_features


HORIZONS = (1, 4, 16, 64)
MODES = ("fixed", "rule", "neighbor", "ann")
SEED = 2783


def config(n, nu, steps):
    return Config(cells=n, dt=.0025/n, viscosity=nu, steps=steps, warm_start=True)


def cases(sizes, warps, viscosities, horizons):
    return [{"config": asdict(config(n, nu, h)), "strength": w}
            for n in sizes for w in warps for nu in viscosities for h in horizons]


def design():
    return {"training": cases((14, 23, 35), (.18, .72), (.025, .22), (64,)),
            "training_prefixes": HORIZONS,
            "reserved": cases((19, 29), (.34, .58), (.05, .14), (2, 8, 32)),
            "thresholds": THRESHOLDS, "modes": MODES, "seed": SEED, "backend": "pyamg",
            "quadrature": "Original Q2/Q1 reference assembly on boundary-fixed smooth warped squares",
            "timing": "One discarded full replay per action then two independently shuffled forward/reverse pairs; two full baseline timings per prefix; one CPU thread.",
            "cross_validation": "Hold out every trajectory on one mesh size and also exclude the held prefix from training at all other sizes.",
            "neural_model": "Distinct 8-unit tanh setup and per-solve rate regressors trained jointly with Huber loss on standardized log seconds; setup excludes horizon. Seed 187, Adam lr .01, weight decay .001, 240 epochs.",
            "neighbor": "For each role interpolate each training geometry's solve-rate curve linearly in log horizon and log seconds; inverse-square distance average four geometries in standardized geometry/operator feature space; same additive setup/rate prediction as ANN.",
            "rule": "One train-only split per role over the same operator/mesh/horizon features, minimizing relative replay total.",
            "gate": "Fresh evaluation only if the cross-validated full-time proxy is at least 10% lower than fixed .5 and 2% lower than the best numerical control, with positive gains over that control on every training size.",
            "held_out_metric": "Equal-case geometric mean of median total wall time; two balanced four-mode blocks; field checks on each pair."}


def nsolve(role, steps):
    return 2 * steps if role == "velocity" else steps + 1


def replay(matrix, sequence, role, theta, tolerance):
    """Record a single prefix-preserving walk; timers include checked solver calls."""
    start = perf_counter()
    solver = AMGSolver(matrix, theta, "pyamg", tolerance)
    setup = perf_counter() - start
    histories = [[], []] if role == "velocity" else [[]]
    elapsed = []
    try:
        for i, rhs in enumerate(sequence):
            t = perf_counter()
            history = histories[i % len(histories)]
            guess = None if not history else history[-1]
            if len(history) == 2:
                guess = 2 * history[-1] - history[0]
            answer = solver.solve(rhs, initial_guess=guess)
            history.append(answer)
            if len(history) == 3:
                history.pop(0)
            elapsed.append(perf_counter() - t)
        return {"setup": setup, "solves": elapsed,
                "max_relative_residual": solver.summary()["max_relative_residual"]}
    finally:
        solver.close()


def gather(case, rng):
    cfg = Config(**case["config"])
    report, _, (matrices, rhs) = simulate_case(case, capture=True)
    wall = {str(h): [] for h in HORIZONS}
    for _ in range(2):
        for h in rng.permutation(HORIZONS):
            prefix = {**case, "config": {**case["config"], "steps": int(h)}}
            wall[str(h)].append(simulate_case(prefix)[0]["seconds"])
    roles = {}
    for role in ROLES:
        matrix = matrices[role]
        if len(rhs[role]) != nsolve(role, max(HORIZONS)):
            raise ValueError("Missing captured solve")
        samples = [[] for _ in THRESHOLDS]
        orders = [rng.permutation(len(THRESHOLDS))]
        for _ in range(2):
            order = rng.permutation(len(THRESHOLDS))
            orders.extend((order, order[::-1]))
        for rep, order in enumerate(orders):
            for a in order:
                sample = replay(matrix, rhs[role], role, THRESHOLDS[a], cfg.rtol)
                if rep:
                    samples[a].append(sample)
        x = graph_features(matrix, cfg, role, len(rhs[role]), report["geometry"])
        roles[role] = {"features": x.tolist(), "samples": samples}
    return {"case": case, "baseline_seconds": wall, "roles": roles, "geometry": report["geometry"]}


def rows_for(reports):
    rows = []
    for i, record in enumerate(reports):
        for role in ROLES:
            source = record["roles"][role]
            setup = np.array([[s["setup"] for s in col] for col in source["samples"]])
            steps = np.array([[s["solves"] for s in col] for col in source["samples"]])
            for h in HORIZONS:
                k = nsolve(role, h)
                # Median of the actual per-repeat prefix totals, retaining the
                # pairing of setup and solve measurements for each candidate.
                sums = steps[:, :, :k].sum(axis=-1)
                total = np.median(setup + sums, axis=1)
                x = np.array(source["features"])
                x[2] = np.log2(k)
                rows.append({"id": i, "cells": record["case"]["config"]["cells"], "role": role,
                             "h": h, "features": x.tolist(), "setup": np.median(setup, axis=1),
                             "rate": np.median(sums / k, axis=1), "total": total,
                             "wall": float(np.median(record["baseline_seconds"][str(h)])),
                             "cost_ratio": (total / total[BASE]).tolist()})
    return rows


def fit_ann(rows):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(187)
    weights = {}
    nets, tensors = [], []
    for name in ("setup", "rate"):
        use = rows
        if name == "setup":
            use = list({(r["id"], r["role"]): r for r in rows}.values())
        x = np.array([r["features"] for r in use], dtype=np.float32)
        if name == "setup":
            x = np.delete(x, 2, axis=1)
        y = np.log(np.stack([r[name] for r in use])).astype(np.float32)
        xm, xs, ym, ys = x.mean(0), x.std(0).clip(.001), y.mean(0), y.std(0).clip(.02)
        nets.append(nn.Sequential(nn.Linear(x.shape[1], 8), nn.Tanh(), nn.Linear(8, len(THRESHOLDS))))
        tensors.append((torch.from_numpy((x - xm) / xs), torch.from_numpy((y - ym) / ys)))
        weights.update({name + k: v for k, v in (("_xm", xm), ("_xs", xs), ("_ym", ym), ("_ys", ys))})
    opt = torch.optim.Adam([p for net in nets for p in net.parameters()], lr=.01, weight_decay=.001)
    for _ in range(240):
        opt.zero_grad()
        loss = sum(nn.functional.smooth_l1_loss(net(x), y) for net, (x, y) in zip(nets, tensors))
        loss.backward()
        opt.step()
    for net, name in zip(nets, ("setup", "rate")):
        for key, p in zip(("_w1", "_b1", "_w2", "_b2"), net.parameters()):
            weights[name + key] = p.detach().numpy()
    return weights


def ann_times(weights, x, k):
    terms = []
    for name in ("setup", "rate"):
        z = np.delete(x, 2) if name == "setup" else x
        z = (z - weights[name+"_xm"]) / weights[name+"_xs"]
        hidden = np.tanh(z @ weights[name+"_w1"].T + weights[name+"_b1"])
        out = hidden @ weights[name+"_w2"].T + weights[name+"_b2"]
        terms.append(np.exp(out * weights[name+"_ys"] + weights[name+"_ym"]))
    return terms[0] + k * terms[1]


def fit_neighbor(rows):
    models = {}
    for role in ROLES:
        cases = {}
        for r in rows:
            if r["role"] == role:
                cases.setdefault(r["id"], []).append(r)
        ordered = [sorted(group, key=lambda r: r["h"]) for group in cases.values()]
        feature = np.array([np.delete(g[0]["features"], 2) for g in ordered])
        models[role] = {"x": feature, "scale": feature.std(axis=0).clip(.001),
                        "setup": np.log(np.array([g[0]["setup"] for g in ordered])),
                        "rate": np.log(np.array([[r["rate"] for r in g] for g in ordered])),
                        "h": np.array([np.log2(nsolve(role, r["h"])) for r in ordered[0]])}
    return models


def neighbor_times(model, x, k):
    geom = np.delete(x, 2)
    d2 = np.sum(((model["x"] - geom) / model["scale"])**2, axis=1)
    inds = np.argsort(d2, kind="stable")[:4]
    w = 1. / np.maximum(d2[inds], 1e-8)
    w /= w.sum()
    curves = w @ model["rate"][inds].reshape(len(inds), -1)
    curves = curves.reshape(len(model["h"]), len(THRESHOLDS))
    rate = [np.interp(np.log2(k), model["h"], column) for column in curves.T]
    return np.exp(w @ model["setup"][inds]) + k * np.exp(rate)


def choose(model, mode, role, x, k):
    if mode == "fixed":
        return BASE
    if mode == "rule":
        c, cut, left, right = model[role]["rule"]
        return left if x[c] <= cut else right
    times = ann_times(model, x, k) if mode == "ann" else neighbor_times(model[role], x, k)
    return int(times.argmin())


def fit(rows):
    return {"rule": fit_controls(rows), "neighbor": fit_neighbor(rows), "ann": fit_ann(rows), "fixed": None}


def validation(rows):
    cases = {}
    for n in sorted({r["cells"] for r in rows}):
        for h in HORIZONS:
            model = fit([r for r in rows if r["cells"] != n and r["h"] != h])
            for r in rows:
                if r["cells"] != n or r["h"] != h:
                    continue
                role, x = r["role"], np.array(r["features"])
                action = {m: choose(model[m], m, role, x, nsolve(role, h)) for m in MODES}
                action["oracle"] = int(r["total"].argmin())
                key = r["id"], h
                case = cases.setdefault(key, {"id": r["id"], "cells": n, "h": h, "wall": r["wall"],
                                               "deltas": dict.fromkeys(action, 0.), "actions": {}})
                case["actions"][role] = {m: THRESHOLDS[j] for m, j in action.items()}
                for m, j in action.items():
                    case["deltas"][m] += float(r["total"][j] - r["total"][BASE])
    data = list(cases.values())
    for case in data:
        case["estimated_wall_ratios"] = {m: 1. + d / case["wall"] for m, d in case.pop("deltas").items()}
        if min(case["estimated_wall_ratios"].values()) <= 0.:
            raise ValueError("A replay saving exceeded full measured baseline time")
    def ratios(records):
        return {m: float(np.exp(np.mean(np.log([r["estimated_wall_ratios"][m] for r in records]))))
                for m in (*MODES, "oracle")}
    overall = ratios(data)
    folds = {str(n): ratios([r for r in data if r["cells"] == n]) for n in sorted({r["cells"] for r in data})}
    strongest = min(("fixed", "rule", "neighbor"), key=overall.get)
    gate = (overall["ann"] <= .90 and overall["ann"] <= .98 * overall[strongest] and
            all(v["ann"] < v[strongest] for v in folds.values()))
    return {"overall": overall, "by_size": folds, "strongest_control": strongest, "gate_passed": gate,
            "by_horizon": {str(h): ratios([r for r in data if r["h"] == h]) for h in HORIZONS}, "cases": data}


def save_models(models, out):
    save(out / "rule.json", models["rule"])
    np.savez(out / "ann.npz", **models["ann"])
    np.savez(out / "neighbor.npz", **{role + "_" + k: v for role, model in models["neighbor"].items()
                                      for k, v in model.items()})


def selector(mode, out):
    if mode == "fixed":
        return None
    def build(cfg, geometry):
        if mode == "rule":
            model = json.loads((out / "rule.json").read_text())
        else:
            with np.load(out / f"{mode}.npz", allow_pickle=False) as data:
                model = dict(data)
            if mode == "neighbor":
                model = {r: {k[len(r)+1:]: v for k, v in model.items() if k.startswith(r + "_")} for r in ROLES}
        def select(matrix, role, horizon):
            x = graph_features(matrix, cfg, role, horizon, geometry)
            return THRESHOLDS[choose(model, mode, role, x, horizon)]
        return select
    return build


def evaluate(out, cases_to_test):
    rng = np.random.default_rng(SEED+1)
    summary = []
    for i, case in enumerate(cases_to_test):
        for m in MODES:
            simulate_case(case, selector(m, out))
        rounds = []
        for _ in range(2):
            perm = rng.permutation(MODES)
            for offset in rng.permutation(4):
                order = perm[(np.array([0, 1, 3, 2]) + offset) % 4].tolist()
                runs, fields = {}, {}
                for mode in order:
                    runs[mode], fields[mode], _ = simulate_case(case, selector(mode, out))
                for mode in MODES:
                    diffs = {f: float(np.max(np.abs(fields[mode][f] - fields["fixed"][f]))) for f in ("u", "v", "p")}
                    if not np.isfinite(list(diffs.values())).all() or max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
                        raise RuntimeError(f"Fields disagree for {mode} on {case}: {diffs}")
                    runs[mode]["field_differences"] = diffs
                rounds.append({"order": order, "runs": runs})
                save(out / f"paired-{i}.json", {"case": case, "rounds": rounds})
        summary.append({m: float(np.median([r["runs"][m]["seconds"] for r in rounds])) for m in MODES})
    save(out / "paired-summary.json", {"case_medians": summary,
         "overall_ratios": {m: float(np.exp(np.mean([np.log(r[m]/r["fixed"]) for r in summary]))) for m in MODES}})


def main(output):
    out = new_directory(output)
    protocol = design()
    save(out / "design.json", {**protocol, "versions": versions("pyamg")})
    rng = np.random.default_rng(SEED)
    reports = []
    start = perf_counter()
    for i in rng.permutation(len(protocol["training"])):
        reports.append(gather(protocol["training"][i], rng))
        save(out / f"training-{len(reports):02d}.json", reports[-1])
        print("training trajectories", len(reports), "/", len(protocol["training"]), flush=True)
    rows = rows_for(reports)
    result = validation(rows)
    result["local_collection_and_validation_seconds"] = perf_counter() - start
    save(out / "validation.json", result)
    save_models(fit(rows), out)
    print("training-only full-wall proxies", result["overall"], "gate", result["gate_passed"], flush=True)
    if result["gate_passed"]:
        evaluate(out, protocol["reserved"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)

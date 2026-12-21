"""Screen stock scalar PyAMG thresholds sampled between matrix strength breakpoints."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from benchmark_graded import fit_controls
from benchmark_selector import VelocitySelector, train
from benchmark_threshold_horizon import cases, fit_neighbor, nsolve, replay
from benchmark_warped_thresholds import BASE, ROLES, THRESHOLDS, save, simulate_case
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, versions
from ns_amg.warped_mesh import graph_features


PREFIXES = (1, 8, 32)
NOLD = len(THRESHOLDS)
BINS = ((1e-5, .025), (.025, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.))
METHODS = ("fixed", "old_rule", "old_neighbor", "old_rank", "rule", "neighbor", "rank", "ann")
SEED = 8141


def graph_thresholds(matrix):
    """Stock CSR classical 'abs' convention. Only numeric thresholds are reused.

    Ratio = |a_ij| / max_{k != i}|a_ik|. Positive and negative off-diagonals
    both count. Diagonal entries, zero edges and rows with no off-diagonals
    contribute no breakpoints. The compiled kernel compares by multiplication
    with >=; use gap midpoints so rounding/equality at breakpoints is immaterial.
    """
    matrix = matrix.tocsr()
    row = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    off = (row != matrix.indices) & (matrix.data != 0.)
    magnitudes = np.abs(matrix.data[off])
    peaks = np.zeros(matrix.shape[0])
    np.maximum.at(peaks, row[off], magnitudes)
    ratios = np.sort(magnitudes / peaks[row[off]])
    candidates = list(THRESHOLDS)
    for lo, hi in BINS:
        quantiles = (.25, .5, .75) if hi <= .1 else (.5,)
        values = ratios[np.searchsorted(ratios, lo, side="right"):np.searchsorted(ratios, hi)]
        if not len(values):
            # Finite distinct scalar choices remain meaningful on coarser levels.
            candidates.extend(lo + q*(hi-lo) for q in quantiles)
            continue
        breaks, counts = np.unique(values, return_counts=True)
        edges = np.r_[lo, breaks, hi]
        width = np.diff(edges)
        rank = np.r_[0., np.cumsum(counts) / len(values)]
        # Ignore roundoff-width gaps between nearly tied edges. Do not merge
        # graph-equivalent scalar thresholds in the actual hierarchy/replays.
        valid = np.flatnonzero(width > 1e-10)
        if not valid.size:
            raise ValueError("No resolved candidate gap in threshold stratum")
        for q in quantiles:
            gap = valid[np.argmin(np.abs(rank[valid] - q))]
            candidates.append(.5 * (edges[gap] + edges[gap+1]))
    return np.asarray(candidates)


def protocol():
    return {"training": cases((16, 25, 35), (.18, .72), (.04, .28), (32,)),
            "reserved": cases((21, 30), (.34, .58), (.07, .16), (4, 16)),
            "training_prefixes": PREFIXES, "legacy_thresholds": THRESHOLDS, "bins": BINS,
            "map": "Weighted empirical off-diagonal magnitude ratio quantiles .25/.50/.75 below .1 and median elsewhere. Select midpoint of resolved gap, minimum gap width 1e-10. Empty stratum uses uniform interior points.",
            "timing": "One shuffled warmup then two independent shuffled forward/reverse pairs, exact scalar reused only on float equality. Setup and warm checked solves recorded on fixed RHS path; two direct fixed full runs per prefix.",
            "validation": "Exclude the complete mesh size, including all warp, viscosity, horizon and role rows, per fold. Ratios equally weighted per configuration and horizon.",
            "model": "Existing seeded 8-hidden-unit tanh cost MLP trained on log replay ratios. Two rank/curve controls use inverse-square four-nearest training geometries with linear log-horizon interpolation. One-split rule fitted per role. Compare both grids.",
            "gate": "Require >=2% optimistic full-wall headroom of expanded oracle beyond legacy oracle, >=10% ANN gain over fixed, >=2% ANN gain over the fastest numerical control. All tests reserved if screen fails.",
            "held_out": "If gate passes, fit on training only, measure fixed/strongest numerical control/ANN on all reserved cases in six paired rounds including model loading and feature extraction, validate all fields.",
            "seed": SEED, "modes": METHODS}


def collect(case, rng):
    cfg = Config(**case["config"])
    baseline, _, (matrices, sequences) = simulate_case(case, capture=True)
    wall = {str(h): [] for h in PREFIXES}
    for _ in range(2):
        for h in rng.permutation(PREFIXES):
            prefix = {**case, "config": {**case["config"], "steps": int(h)}}
            wall[str(h)].append(simulate_case(prefix)[0]["seconds"])
    records = {}
    for role, a in matrices.items():
        slots = graph_thresholds(a)
        unique, mapping = np.unique(slots, return_inverse=True)
        samples = [[] for _ in unique]
        orders = [rng.permutation(len(unique))]
        for _ in range(2):
            perm = rng.permutation(len(unique))
            orders.extend([perm, perm[::-1]])
        for rep, order in enumerate(orders):
            for j in order:
                try:
                    measured = replay(a, sequences[role], role, unique[j], cfg.rtol)
                except RuntimeError as exc:
                    if unique[j] == THRESHOLDS[BASE] or not str(exc).startswith("CG failed"):
                        raise
                    # Record failure explicitly. No failed long path is claimed
                    # as a measured speed winner on any of its shorter prefixes.
                    measured = {"failure": str(exc)}
                if rep:
                    samples[j].append(measured)
        x = graph_features(a, cfg, role, len(sequences[role]), baseline["geometry"])
        records[role] = {"features": x.tolist(), "unique": unique.tolist(),
                         "mapping": mapping.tolist(), "samples": samples}
    return {"case": case, "wall": wall, "roles": records}


def make_rows(records):
    rows = []
    for case_id, case in enumerate(records):
        for role in ROLES:
            record = case["roles"][role]
            mapping = np.array(record["mapping"])
            for h in PREFIXES:
                k = nsolve(role, h)
                pairs = np.full((len(record["unique"]), 4, 2), np.nan)
                for j, samples in enumerate(record["samples"]):
                    for rep, s in enumerate(samples):
                        if "failure" not in s:
                            pairs[j, rep] = (s["setup"], sum(s["solves"][:k]))
                pairs = pairs[mapping]
                bad = ~np.isfinite(pairs).all(axis=(1, 2))
                # 100x measured baseline only for selector training penalties.
                pairs[bad] = 100 * pairs[BASE]
                total = np.median(pairs.sum(axis=2), axis=1)
                x = record["features"].copy()
                x[2] = np.log2(k)
                rows.append({"id": case_id, "cells": case["case"]["config"]["cells"], "h": h, "role": role,
                             "features": x, "split": "train", "cost_ratio": (total / total[BASE]).tolist(),
                             "theta": np.asarray(record["unique"])[mapping], "setup": np.median(pairs[:,:,0],axis=1),
                             "rate": np.median(pairs[:,:,1],axis=1)/k, "ranks": rankdata(total), "total": total,
                             "bad": bad, "rep_totals": pairs.sum(axis=2), "wall": np.median(case["wall"][str(h)])})
    return rows


def fit(rows, out):
    old = [dict(r, cost_ratio=r["cost_ratio"][:NOLD]) for r in rows]
    models = {"old_rule": fit_controls(old), "rule": fit_controls(rows), "curves": fit_neighbor(rows)}
    # The rank interpolant has its own ranks within each action set, but uses
    # identical training geometries and horizons to the timing interpolant.
    for role in ROLES:
        groups = {}
        for r in rows:
            if r["role"] == role:
                groups.setdefault(r["id"], []).append(r)
        groups = [sorted(g, key=lambda r: r["h"]) for g in groups.values()]
        for mode, stop in (("old_rank", NOLD), ("rank", None)):
            models["curves"][role][mode] = np.array([[rankdata(r["total"][:stop]) for r in g] for g in groups])
    out.mkdir()
    models["ann"] = VelocitySelector(train(rows, out, "cost.npz"))
    save(out / "rules.json", {k: models[k] for k in ("old_rule", "rule")})
    np.savez(out / "curves.npz", **{r + "_" + k: v for r, data in models["curves"].items() for k, v in data.items()})
    return models


def choose(mode, models, role, x, k):
    if mode == "fixed":
        return BASE
    if mode.endswith("rule"):
        col, cut, lo, hi = models[mode][role]["rule"]
        return lo if x[col] <= cut else hi
    if mode == "ann":
        return int(models[mode].scores(np.asarray(x, dtype=np.float32)).argmin())
    m = models["curves"][role]
    d2 = np.sum(((np.delete(x, 2) - m["x"])/m["scale"])**2, axis=1)
    idx = np.argsort(d2, kind="stable")[:4]
    w = 1 / np.maximum(d2[idx], 1e-8)
    w /= w.sum()
    ranks = mode.endswith("rank")
    curve = m[mode] if ranks else m["rate"]
    combined = np.einsum("i,ijk->jk", w, curve[idx])
    values = np.array([np.interp(np.log2(k), m["h"], c) for c in combined.T])
    if not ranks:
        values = np.exp(w @ m["setup"][idx]) + k * np.exp(values)
    return int(values[:NOLD if mode.startswith("old_") else None].argmin())


def screen(rows, out):
    cases_predicted = {}
    for size in sorted({r["cells"] for r in rows}):
        models = fit([r for r in rows if r["cells"] != size], out / f"excluding-{size}")
        for r in rows:
            if r["cells"] != size:
                continue
            h, role = r["h"], r["role"]
            picks = {m: choose(m, models, role, r["features"], nsolve(role, h)) for m in METHODS}
            picks.update(oracle=int(r["total"].argmin()), old_oracle=int(r["total"][:NOLD].argmin()))
            cfg = cases_predicted.setdefault((r["id"], h), {"id":r["id"], "size":size, "h":h,
                    "thresholds":{}, "ratios": dict.fromkeys(picks, 1.)})
            cfg["thresholds"][role] = {m: float(r["theta"][j]) for m, j in picks.items()}
            for m, j in picks.items():
                if r["bad"][j] or cfg["ratios"][m] is None:
                    cfg["ratios"][m] = None
                else:
                    cfg["ratios"][m] += (r["total"][j] - r["total"][BASE]) / r["wall"]
            # Select in one randomized forward/reverse pair, evaluate the cost
            # in the other, then reverse. This exposes optimistic winner bias.
            for label, stop in (("split_oracle", None), ("split_old_oracle", NOLD)):
                times = r["rep_totals"][:stop]
                delta = []
                for first, second in ((slice(0,2), slice(2,4)), (slice(2,4),slice(0,2))):
                    j = np.median(times[:,first], axis=1).argmin()
                    delta.append(np.median(times[j,second]) - np.median(times[BASE,second]))
                cfg["ratios"][label] = cfg["ratios"].get(label, 1.) + np.mean(delta)/r["wall"]
    data = list(cases_predicted.values())
    def combine(items):
        results = {}
        for m in items[0]["ratios"]:
            vals = [case["ratios"][m] for case in items]
            if any(v is not None and v <= 0. for v in vals):
                raise ValueError("Replay gain exceeds full wall")
            results[m] = None if None in vals else float(np.exp(np.mean(np.log(vals))))
        return results
    aggregate = combine(data)
    control = min((m for m in METHODS if m != "ann" and aggregate[m] is not None), key=aggregate.get)
    incremental = 1 - aggregate["oracle"]/aggregate["old_oracle"]
    gate = (incremental >= .02 and aggregate["ann"] is not None and aggregate["ann"] <= .90 and
            aggregate["ann"] <= .98*aggregate[control])
    return {"aggregate": aggregate, "strongest_control": control, "incremental_oracle_gain": incremental,
            "any_candidate_failed_rows": sum(bool(r["bad"].any()) for r in rows), "gate_passed": gate,
            "by_horizon": {str(h): combine([r for r in data if r["h"]==h]) for h in PREFIXES},
            "cases": data}


def evaluate(out, source, control, cases):
    rng = np.random.default_rng(SEED+1)
    modes = list(dict.fromkeys(("fixed", control, "ann")))
    def policy(mode):
        if mode == "fixed":
            return None
        def build(cfg, geometry):
            if mode.endswith("rule"):
                models = json.loads((source / "rules.json").read_text())
            elif mode == "ann":
                models = {"ann": VelocitySelector(source / "cost.npz")}
            else:
                with np.load(source / "curves.npz") as archive:
                    models = {"curves": {r: {k[len(r)+1:]: archive[k] for k in archive.files if k.startswith(r+"_")}
                                         for r in ROLES}}
            def select(a, role, horizon):
                x = graph_features(a, cfg, role, horizon, geometry)
                j = choose(mode, models, role, x, horizon)
                return THRESHOLDS[j] if j < NOLD else graph_thresholds(a)[j]
            return select
        return build
    for i, case in enumerate(cases):
        for mode in modes:
            simulate_case(case, policy(mode))
        rounds = []
        for _ in range(3):
            perm = rng.permutation(modes)
            for order in (perm, perm[::-1]):
                runs, fields = {}, {}
                for mode in order:
                    runs[mode], fields[mode], _ = simulate_case(case, policy(mode))
                for m in modes:
                    errs = {f: float(np.max(np.abs(fields[m][f] - fields["fixed"][f]))) for f in ("u", "v", "p")}
                    if not np.isfinite(list(errs.values())).all() or max(errs["u"], errs["v"]) > 1e-6 or errs["p"] > 1e-5:
                        raise RuntimeError(f"Physical fields disagree: {errs}")
                    runs[m]["field_differences"] = errs
                rounds.append({"order": order.tolist(), "runs": runs})
                save(out / f"paired-{i}.json", {"case": case, "rounds": rounds})


def main(output):
    out = new_directory(output)
    design = protocol()
    save(out / "design.json", {**design, "versions": versions("pyamg")})
    records = []
    rng = np.random.default_rng(SEED)
    start = perf_counter()
    for i in rng.permutation(len(design["training"])):
        records.append(collect(design["training"][i], rng))
        save(out / f"training-{len(records):02d}.json", records[-1])
        print("training trajectories", len(records), "/", len(design["training"]), flush=True)
    rows = make_rows(records)
    result = screen(rows, out)
    result["collection_and_validation_seconds"] = perf_counter() - start
    fit(rows, out / "all-training")
    save(out / "screen.json", result)
    print("proxy ratios", result["aggregate"], "gate", result["gate_passed"], flush=True)
    if result["gate_passed"]:
        evaluate(out, out / "all-training", result["strongest_control"], design["reserved"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)

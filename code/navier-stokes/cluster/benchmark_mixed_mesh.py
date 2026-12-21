"""Larger CPU-only scalar threshold study with boundary grading and physical warping."""

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
from scipy.stats import qmc
from skfem import MeshQuad

from benchmark_warm_policy import replay
from benchmark_warped_thresholds import BASE, ROLES, THRESHOLDS, save
from ns_amg.fem import Config, simulate
from ns_amg.linear import SolverChoice
from ns_amg.pipeline import versions
from ns_amg.warped_mesh import graph_features


STRATA = ("uniform", "graded", "warped", "combined")
MODES = ("fixed", "constant", "rule", "knn", "forest", "ann")
SEED = 3085


def cases(sizes, per_stratum, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for stratum in STRATA:
            points = qmc.LatinHypercube(d=3, seed=int(rng.integers(2**31))).random(per_stratum)
            steps = rng.permutation(np.resize([6, 12, 24], per_stratum))
            for (u, v, w), horizon in zip(points, steps):
                grade = 2 * u if stratum in ("graded", "combined") else 0.0
                warp = 0.8 * v if stratum in ("warped", "combined") else 0.0
                cfg = Config(
                    cells=n,
                    viscosity=0.008 * (0.7 / 0.008) ** w,
                    steps=int(horizon),
                    dt=0.0016 / n,
                    warm_start=True,
                )
                rows.append(dict(config=asdict(cfg), grading=grade, strength=warp, stratum=stratum))
    return rows


def protocol():
    return dict(
        train=cases((18, 26, 38, 50, 64, 78), 6, SEED),
        test=cases((34, 57, 73), 3, SEED + 500),
        actions=list(THRESHOLDS),
        modes=MODES,
        seed=SEED,
        backend="pyamg",
        label_repeats=3,
        data="Uniform square, symmetric tanh grading of y, then antisymmetric physical warp; "
        "stratified Latin hypercube independently seeded per mesh size and geometry stratum. "
        "Every size/stratum has all three horizons, log-uniform viscosities.",
        physics="Warm Q2/Q1, reference order-6 quadrature, 1e-9 linear tolerance; positive Jacobian "
        "and singular value bound on every discrete element; transformed CFL <=0.5, weak divergence <1e-8.",
        estimand="Equal weight per physical case; geometric mean wall ratio. Group hold one training size out. "
        "CV uses measured change in AMG replay costs added to a separately measured full fixed time. "
        "Final test times actual simulations including policy features/loading.",
        ann="Independent per-role 32-16 tanh MLP with linear skip in log-cost space, anchored to fixed .5; "
        "AdamW, 300 epochs, lr .006, weight_decay .004, average of Huber cost and Huber pair differences "
        "with 0.15 additional pairwise logistic ranking weighted by clipped absolute cost difference.",
        controls="Per-role train-optimal constant, one-split cost rule, four inverse-distance neighbors, "
        "32 bootstrapped multioutput regression trees, feature subsampling sqrt(d), max depth 5, min leaf 4.",
        features="Original 10 role/context/graph features, grading and warp, and mean counts of negative "
        "connections relative to each row's strongest negative offdiagonal at six candidate thresholds.",
        gate="Require valid ANN, >=10% CV estimated reduction vs fixed, >=1% reduction vs strongest valid control "
        "and lower 5% paired, two-stage size/case bootstrap bound >0 vs the best valid control; if not, stop. "
        "Failures in learned/benchmark actions disqualify that policy as a deployable winner.",
        test_protocol="36 untouched cases, six balanced Williams rounds per case after one untimed simulation "
        "per arm; individual case restarted on interruption. Field max difference <=1e-6 u/v, 1e-5 p.",
        cutoff="2026-11-28T08:45:00Z",
    )


def geometry(n, grade, warp):
    grid = np.linspace(0, 1, n + 1)
    ys = 0.5 * (1 + np.tanh(grade * (2 * grid - 1)) / np.tanh(grade)) if grade else grid
    original = MeshQuad.init_tensor(grid, ys)
    x, y = original.p
    f = warp / (3 * np.pi)
    p = np.array(
        [
            x + f * np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
            y - f * np.sin(np.pi * y) ** 2 * np.sin(2 * np.pi * x),
        ]
    )
    boundary = original.boundary_nodes()
    p[:, boundary] = original.p[:, boundary]
    mesh = MeshQuad(p, original.t)
    if not np.all(np.any((p[:, boundary] == 0) | (p[:, boundary] == 1), axis=0)):
        raise ValueError("Mapped boundary left unit square")
    # The min signed det of a bilinear Jacobian and max of its spectral norm occur at corners.
    # Their quotient bounds the least singular value throughout each physical cell.
    p0, p1, p2, p3 = (n * p[:, mesh.t]).transpose(1, 0, 2)
    dets, high = [], []
    for u in (p3 - p0, p2 - p1):
        for v in (p1 - p0, p2 - p3):
            det = u[0] * v[1] - u[1] * v[0]
            trace = np.sum(u * u + v * v, axis=0)
            dets.append(det)
            high.append(np.sqrt((trace + np.sqrt(np.maximum(0, trace**2 - 4 * det**2))) / 2))
    det, mx = np.min(dets, axis=0), np.max(high, axis=0)
    lo = det / mx
    if not np.isfinite(lo).all() or lo.min() <= 0:
        raise ValueError("Tangled or singular quadrilateral")
    return mesh, dict(
        minimum_determinant=float(det.min()),
        minimum_singular_bound=float(lo.min()),
        p90_condition_bound=float(np.quantile(mx / lo, 0.9)),
        grading=grade,
        strength=warp,
    )


def features(a, cfg, role, horizon, geom):
    basic = graph_features(a, cfg, role, horizon, geom)
    idx = np.linspace(0, a.shape[0] - 1, min(256, a.shape[0]), dtype=int)
    sample = a[idx]
    groups = np.repeat(np.arange(len(idx)), np.diff(sample.indptr))
    weight = np.maximum(-sample.data, 0.0)
    weight[sample.indices == idx[groups]] = 0.0
    strongest = np.maximum.reduceat(weight, sample.indptr[:-1])
    counts = [np.sum((weight > 0) & (weight >= t * strongest[groups])) / len(idx) for t in THRESHOLDS]
    return np.r_[basic, geom["grading"], geom["strength"], counts]


def run_case(case, build=None, capture=False):
    start = perf_counter()
    cfg = Config(**case["config"])
    mesh, geom = geometry(cfg.cells, case["grading"], case["strength"])
    selector = build(cfg, geom) if build else None
    rep, fields, payload = simulate(cfg, "pyamg", selector, capture, mesh=mesh)
    cfl = np.sqrt(2) * max(d["cfl"] for d in rep["diagnostics"]) / geom["minimum_singular_bound"]
    if not np.isfinite(cfl) or cfl > 0.5 or max(d["weak_divergence"] for d in rep["diagnostics"]) > 1e-8:
        raise ValueError(f"Numerical check failed (CFL={cfl})")
    return (
        dict(
            seconds=perf_counter() - start,
            geometry=geom,
            cfl_bound=float(cfl),
            linear=rep["linear"],
            final_diagnostics=rep["diagnostics"][-1],
        ),
        fields,
        payload,
    )


def numeric_check():
    results = []
    for n in (12, 24, 48):
        c = dict(
            config=asdict(Config(cells=n, steps=n // 3, dt=0.0016 / n, viscosity=0.1, warm_start=True)),
            grading=2.0,
            strength=0.8,
        )
        rep = run_case(c)[0]
        results.append(dict(n=n, **rep["final_diagnostics"], **rep["geometry"], cfl_bound=rep["cfl_bound"]))
    if not all(
        np.all(np.diff([r[k] for r in results]) < 0) for k in ("velocity_l2_error", "pressure_l2_error")
    ):
        raise ValueError(f"Manufactured refinement did not converge on combined mesh: {results}")
    return results


def collect(case, index):
    rng = np.random.default_rng([SEED, index])
    cfg = Config(**case["config"])
    base, _, (ops, b) = run_case(case, capture=True)
    wall = [run_case(case)[0]["seconds"]]
    rows = []
    for role in ROLES:
        a = ops[role]
        x = features(a, cfg, role, len(b[role]), base["geometry"])
        perm = rng.permutation(6)
        orders = [
            rng.permutation(6),
            *(perm[(np.array([0, 1, 5, 2, 4, 3]) + j) % 6] for j in rng.permutation(6)[:3]),
        ]
        samples = [[] for _ in THRESHOLDS]
        failed = {}
        for idx, order in enumerate(orders):
            for t in order:
                j = int(t)
                if j in failed:
                    continue
                try:
                    seconds = replay(
                        a,
                        b[role],
                        SolverChoice(theta=THRESHOLDS[j]),
                        cfg.rtol,
                        2 if role == "velocity" else 1,
                        backend="pyamg",
                    )
                except RuntimeError as exc:
                    if j == BASE or not str(exc).startswith("CG failed"):
                        raise
                    failed[j] = str(exc)
                    continue
                if idx:
                    samples[j].append(seconds)
        med = [float(np.median(s)) if i not in failed else None for i, s in enumerate(samples)]
        rows.append(
            dict(
                role=role,
                features=x.tolist(),
                seconds=samples,
                failures=failed,
                cost_ratio=[v / med[BASE] if v is not None else 100.0 for v in med],
            )
        )
        wall.append(run_case(case)[0]["seconds"])
    return dict(
        case=case, roles=rows, baseline_seconds=wall, geometry=base["geometry"], cfl_bound=base["cfl_bound"]
    )


def read(path):
    return json.loads(path.read_text())


def stop_if_late(d):
    if time() >= datetime.fromisoformat(d["cutoff"].replace("Z", "+00:00")).timestamp() - 60:
        raise SystemExit("Scheduled study deadline reached")


def main(out):
    d = json.loads(json.dumps(protocol()))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "design.json"
    if path.exists():
        if read(path)["protocol"] != d:
            raise ValueError("Study design differs from existing checkpoint")
    else:
        if any(out.iterdir()):
            raise ValueError("Unrecognized output directory")
        save(path, dict(protocol=d, versions=versions("pyamg"), load=os.getloadavg()))
    key = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    stop_if_late(d)
    if not (out / "verification.json").exists():
        save(out / "verification.json", numeric_check())
    order = np.random.default_rng(SEED + 2).permutation(len(d["train"]))
    start = perf_counter()
    reports = {}
    for count, idx in enumerate(order, 1):
        stop_if_late(d)
        case = d["train"][idx]
        file = out / f"label-{idx:03}.json"
        if file.exists():
            packet = read(file)
            if packet["key"] != key or packet["record"]["case"] != case:
                raise ValueError(f"Checkpoint mismatch: {file}")
            report = packet["record"]
        else:
            report = collect(case, int(idx))
            save(file, dict(key=key, record=report, load=os.getloadavg()))
        reports[int(idx)] = report
        print(
            "labels",
            count,
            len(order),
            "n",
            case["config"]["cells"],
            f"{perf_counter()-start:.1f}s",
            flush=True,
        )
    from mixed_mesh_models import finish

    finish(out, [reports[i] for i in sorted(reports)], d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)

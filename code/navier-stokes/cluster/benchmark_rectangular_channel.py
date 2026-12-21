"""Threshold-only PyAMG in physical, periodic, body-forced rectangular channels."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter, time
import json

import numpy as np
from scipy.sparse import csr_matrix, diags
from skfem import Basis, ElementQuad1, ElementQuad2, MeshQuad, asm
from skfem.models.poisson import mass, laplace

from benchmark_graded import ROLES
from benchmark_warm_policy import replay
from benchmark_warped_thresholds import BASE, THRESHOLDS, save
from mixed_mesh_models import fit, load, pick, store_models
from ns_amg.fem import Config, Discretization, divergence_x, divergence_y, exact, forcing, load as linear_load
from ns_amg.linear import AMGSolver, SolverChoice
from ns_amg.pipeline import versions


MODES = ("fixed", "constant", "rule", "knn", "forest", "ann")
SEED = 27513


def cases(sizes, aspects, nus, steps):
    return [
        {
            "cfg": asdict(Config(cells=n, dt=0.003 / n, steps=s, viscosity=nu, warm_start=True)),
            "length": float(length),
        }
        for n in sizes
        for length in aspects
        for nu in nus
        for s in steps
    ]


def design():
    return dict(
        train=cases((24, 36, 48, 60), (1, 2, 4), (0.025, 0.2), (8, 16)),
        heldout=cases((32, 52), (1, 1.5, 3, 4), (0.06, 0.3), (12,)),
        actions=list(THRESHOLDS),
        modes=list(MODES),
        geometry="Physical [0,L]×[0,1], n×n quads, hx=L/n, hy=1/n. Conforming periodic x and no-slip y walls. "
        "Body-forced manufactured vortices with kx=2pi/L, ky=pi and periodic pressure; no imposed mean pressure drop.",
        solver="Identical mass-lumped first-order Q2/Q1 Navier–Stokes, order-6 quadrature, previous-two warm extrapolation; "
        "pinned periodic Schur pressure then same physical weighted-mean subtraction; rtol=1e-9.",
        labels="Balanced 6-action Williams blocks, one warmup + three timed blocks for each role on same original warm RHS sequence.",
        estimand="Training opportunity check: fit 4 leave-one-mesh-size-out models, each with 36 physical cases; directly measure "
        "every physical training case 6 Williams rounds per arm after warmup, including all policy startup and PDE work. "
        "If the hindsight training oracle estimate is below 10%, still time the out-of-fold CV to verify.",
        gate="Run the independent cases only if the ANN drops actual OOF full time by 10% vs fixed, beats the one-split rule "
        "and all other controls, and the paired resampled case/round lower 5% confidence bound exceeds zero versus the strongest control.",
        models="Same frozen 32/16-tanh cost-and-ranking residual MLP specification as mixed-scalar-144; independent per role. "
        "Constant, single scalar cost split, four-neighbor cost interpolant, and 32-tree forest. All fit on identical labels and features; "
        "any split on known context uses that one scalar directly.",
        features="log2(n), log2(L), log2(nu*dt*n²), log2(role horizon), role, plus statistics of 256 CSR rows: mean and "
        "p90 off-diagonal/diagonal ratio, mean negative-edge count above each candidate fraction of strongest.",
        tolerance="Conservative physical CFL <=.5, weak divergence <1e-8, final all-field max differences ≤1e-6(u,v),1e-5(p).",
        seed=SEED,
        backend="pyamg",
        stop_epoch=int(datetime.fromisoformat("2026-11-28T09:35:00+01:00").timestamp()),
    )


def identification(basis, n, length, degree, wall):
    # Physical periodic prolongation duplicates x=L from x=0. Velocity rows
    # at both y walls receive no column and therefore have homogeneous trace.
    x, y = basis.doflocs
    ix = np.rint(x / length * (degree * n)).astype(int)
    iy = np.rint(y * (degree * n)).astype(int)
    if not np.allclose(x, ix * length / (degree * n)) or not np.allclose(y, iy / (degree * n)):
        raise ValueError("Periodic mesh is incompatible with tensor Q2/Q1")
    selected = (iy > 0) & (iy < degree * n) if wall else np.ones_like(iy, dtype=bool)
    key = (ix[selected] % (degree * n)) * (degree * n + 1) + iy[selected]
    keys, index = np.unique(key, return_inverse=True)
    p = csr_matrix((np.ones(len(index)), (np.flatnonzero(selected), index)), shape=(len(ix), len(keys)))
    xy = np.stack(
        (length * (keys // (degree * n + 1)) / (degree * n), (keys % (degree * n + 1)) / (degree * n))
    )
    return p, xy


class Channel(Discretization):
    def __init__(self, cfg, length):
        self.config = cfg
        self.flow_modes = (2 / length, 1)
        n = cfg.cells
        mesh = MeshQuad.init_tensor(np.linspace(0, length, n + 1), np.linspace(0, 1, n + 1))
        self.velocity = Basis(mesh, ElementQuad2(), intorder=6)
        self.pressure = Basis(mesh, ElementQuad1(), intorder=6)
        self.pv, self.coords = identification(self.velocity, n, length, 2, True)
        self.pp, _ = identification(self.pressure, n, length, 1, False)
        # Lump physical (unconstrained) velocity mass before merging periodic weights and removing walls.
        mass_vector = np.asarray(asm(mass, self.velocity).sum(axis=1)).ravel()
        self.lump = self.pv.T @ mass_vector
        k = (self.pv.T @ asm(laplace, self.velocity) @ self.pv).tocsr()
        self.predictor = (diags(self.lump / cfg.dt) + cfg.viscosity * k).tocsr()
        self.bx = (self.pp.T @ asm(divergence_x, self.velocity, self.pressure) @ self.pv).tocsr()
        self.by = (self.pp.T @ asm(divergence_y, self.velocity, self.pressure) @ self.pv).tocsr()
        inv = diags(1 / self.lump)
        schur = (self.bx @ inv @ self.bx.T + self.by @ inv @ self.by.T).tocsr()
        self.pressure_matrix = schur[1:, 1:].tocsr()
        self.pressure_weights = np.asarray(asm(mass, self.pressure).sum(axis=1)).ravel()

    def expand(self, x):
        return self.pv @ x

    def momentum_rhs(self, u, v, t):
        uf = self.velocity.interpolate(self.expand(u))
        vf = self.velocity.interpolate(self.expand(v))
        fu, fv = forcing(self.velocity.global_coordinates(), t, self.config.viscosity, *self.flow_modes)
        cu = uf * uf.grad[0] + vf * uf.grad[1]
        cv = uf * vf.grad[0] + vf * vf.grad[1]
        return (
            self.lump * u / self.config.dt + self.pv.T @ asm(linear_load, self.velocity, value=fu - cu),
            self.lump * v / self.config.dt + self.pv.T @ asm(linear_load, self.velocity, value=fv - cv),
        )

    def project(self, u, v, solve):
        div = self.bx @ u + self.by @ v
        if abs(div.sum()) > 1e-10 * max(1.0, np.linalg.norm(div)):
            raise ValueError("Incompatible periodic Neumann pressure RHS")
        pinned = np.r_[0.0, solve(-div[1:] / self.config.dt)]
        u = u + self.config.dt * (self.bx.T @ pinned) / self.lump
        v = v + self.config.dt * (self.by.T @ pinned) / self.lump
        p = self.pp @ pinned
        p -= self.pressure_weights @ p / self.pressure_weights.sum()
        return u, v, p


def full(case, build=None, capture=False):
    start = perf_counter()
    cfg = Config(**case["cfg"])
    length = case["length"]
    select = build(cfg, length) if build else None
    d = Channel(cfg, length)
    matrices = dict(velocity=d.predictor, pressure=d.pressure_matrix)
    snapshots = {r: [] for r in ROLES}
    solvers = {}
    history = {}
    try:
        for role, a in matrices.items():
            horizon = 2 * cfg.steps if role == "velocity" else cfg.steps + 1
            theta = select(a, role, horizon) if select else 0.5
            solvers[role] = AMGSolver(a, theta, "pyamg", cfg.rtol)

        def solve(role, rhs, component):
            if capture:
                snapshots[role].append(rhs.copy())
            prev, last = history.get(component, (None, None))
            guess = last if prev is None else 2 * last - prev
            result = solvers[role].solve(rhs, initial_guess=guess)
            history[component] = (last, result)
            return result

        def pressure(rhs):
            return solve("pressure", rhs, "p")

        u, v, _ = exact(d.coords, 0, *d.flow_modes)
        u, v, p = d.project(u, v, pressure)
        checks = []
        for j in range(1, cfg.steps + 1):
            t = j * cfg.dt
            cfl = 2 * cfg.dt * cfg.cells * (abs(u).max() / length + abs(v).max())
            if not cfl <= 0.5:
                raise RuntimeError("Physical directional CFL exceeded")
            b1, b2 = d.momentum_rhs(u, v, t)
            u, v, p = d.project(solve("velocity", b1, "u"), solve("velocity", b2, "v"), pressure)
            check = d.diagnostics(u, v, p, t)
            if check["weak_divergence"] > 1e-8 or not np.isfinite(list(check.values())).all():
                raise RuntimeError("Physical diagnostics failed")
            checks.append(dict(cfl=float(cfl), **check))
        fields = {"u": d.expand(u), "v": d.expand(v), "p": p}
        result = dict(
            seconds=perf_counter() - start,
            linear={r: s.summary() for r, s in solvers.items()},
            diagnostics=checks[-1],
            max_cfl=max(c["cfl"] for c in checks),
        )
        return result, fields, (matrices, snapshots)
    finally:
        for s in solvers.values():
            s.close()


def features(a, cfg, length, role, h):
    known = [
        np.log2(cfg.cells),
        np.log2(length),
        np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
        np.log2(h),
        int(role == "pressure"),
    ]
    idx = np.linspace(0, a.shape[0] - 1, min(256, a.shape[0]), dtype=int)
    rows = a[idx]
    groups = np.repeat(np.arange(len(idx)), np.diff(rows.indptr))
    diag = rows.indices == idx[groups]
    diagval = np.add.reduceat(np.where(diag, abs(rows.data), 0), rows.indptr[:-1])
    ratio = np.add.reduceat(np.where(diag, 0, abs(rows.data)), rows.indptr[:-1]) / diagval
    neg = np.where(diag, 0, np.maximum(-rows.data, 0))
    maxi = np.maximum.reduceat(neg, rows.indptr[:-1])
    counts = [np.count_nonzero((neg > 0) & (neg >= t * maxi[groups])) / len(idx) for t in THRESHOLDS]
    return np.r_[known, np.mean(ratio), np.quantile(ratio, 0.9), counts]


def collect(case, idx):
    rng = np.random.default_rng([SEED, idx])
    cfg = Config(**case["cfg"])
    result, _, (m, b) = full(case, capture=True)
    wall = [full(case)[0]["seconds"]]
    rows = []
    for role in ROLES:
        perm = rng.permutation(6)
        pattern = np.array([0, 1, 5, 2, 4, 3])
        orders = [rng.permutation(6), *(perm[(pattern + off) % 6] for off in rng.permutation(6)[:3])]
        ts = [[] for _ in THRESHOLDS]
        failures = {}
        for rep, order in enumerate(orders):
            for i in order:
                i = int(i)
                if i in failures:
                    continue
                try:
                    t = replay(
                        m[role],
                        b[role],
                        SolverChoice(theta=THRESHOLDS[i]),
                        cfg.rtol,
                        2 if role == "velocity" else 1,
                        backend="pyamg",
                    )
                except RuntimeError as e:
                    if i == BASE or not str(e).startswith("CG failed"):
                        raise
                    failures[i] = str(e)
                    continue
                if rep:
                    ts[i].append(t)
        base = np.median(ts[BASE])
        rows.append(
            dict(
                role=role,
                seconds=ts,
                failures=failures,
                features=features(m[role], cfg, case["length"], role, len(b[role])).tolist(),
                cost_ratio=[100.0 if i in failures else float(np.median(t) / base) for i, t in enumerate(ts)],
            )
        )
        wall.append(full(case)[0]["seconds"])
    return dict(case=case, rows=rows, base_wall=wall, max_cfl=result["max_cfl"])


def policy(mode, root, simple):
    if mode == "fixed":
        return None

    def build(cfg, length):
        w = simple[mode] if mode in simple else load(root, mode)

        def select(a, role, h):
            m = w[role]
            if mode == "constant":
                return THRESHOLDS[int(m["value"])]
            if mode == "rule":
                col, cut, l, r = m["rule"]
                known = [
                    np.log2(cfg.cells),
                    np.log2(length),
                    np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
                    np.log2(h),
                    int(role == "pressure"),
                ]
                if int(col) < len(known):
                    return THRESHOLDS[int(l if known[int(col)] <= cut else r)]
            return THRESHOLDS[pick(mode, features(a, cfg, length, role, h), m)]

        return select

    return build


def pair(case, order, root, simple):
    runs, fields = {}, {}
    for mode in order:
        try:
            runs[mode], fields[mode], _ = full(case, policy(mode, root, simple))
        except RuntimeError as e:
            if mode == "fixed" or not str(e).startswith("CG failed"):
                raise
            runs[mode] = dict(failure=str(e))
    for mode, val in fields.items():
        diffs = {k: float(np.max(np.abs(v - fields["fixed"][k]))) for k, v in val.items()}
        runs[mode]["differences"] = diffs
        if (
            not np.isfinite(list(diffs.values())).all()
            or max(diffs["u"], diffs["v"]) > 1e-6
            or diffs["p"] > 1e-5
        ):
            runs[mode]["failure"] = "Field mismatch"
    return runs


def evaluate(case, root, target, seed, idx, deadline):
    if target.exists():
        packet = json.loads(target.read_text())
        if packet["case"] != case:
            raise ValueError("Checkpoint case mismatch")
        if len(packet["rounds"]) == 6:
            return packet
    simple = {m: load(root, m) for m in ("constant", "rule")}
    pair(case, MODES, root, simple)
    rng = np.random.default_rng([seed, idx])
    order = rng.permutation(MODES)
    packet = dict(case=case, rounds=[])
    for offset in rng.permutation(6):
        if time() >= deadline - 45:
            raise SystemExit("Study deadline")
        schedule = order[(np.array([0, 1, 5, 2, 4, 3]) + offset) % 6].tolist()
        packet["rounds"].append(dict(order=schedule, runs=pair(case, schedule, root, simple)))
        save(target, packet)
    return packet


def score(packets):
    t = np.array(
        [
            [
                [r["runs"][m]["seconds"] if "failure" not in r["runs"][m] else np.nan for m in MODES]
                for r in p["rounds"]
            ]
            for p in packets
        ]
    )
    med = np.median(t, axis=1)
    valid = np.isfinite(med).all(axis=0)
    score = {
        m: float(1 - np.exp(np.mean(np.log(med[:, i] / med[:, 0])))) if valid[i] else None
        for i, m in enumerate(MODES)
    }
    failures = {m: int((~np.isfinite(t[:, :, i])).sum()) for i, m in enumerate(MODES)}
    strongest = max([m for m in MODES[:-1] if score[m] is not None], key=score.get)
    lower = None
    if valid[-1]:
        n, rounds, _ = t.shape
        rng = np.random.default_rng(SEED + 89)
        ii = rng.integers(n, size=(2500, n, 1))
        jj = rng.integers(rounds, size=(2500, n, rounds))
        boot = np.median(t[ii, jj], axis=2)
        ratios = np.exp(np.mean(np.log(boot[:, :, [-1]] / boot[:, :, :-1]), axis=1))
        lower = float(np.quantile(1 - ratios[:, valid[:-1]].max(axis=1), 0.05))
    return dict(
        wall_time_reduction_vs_fixed=score,
        failures=failures,
        strongest_control=strongest,
        bootstrap_lower_vs_best=lower,
        run_test=bool(valid[-1] and score["ann"] >= 0.10 and score["ann"] > score[strongest] and lower > 0),
    )


def refinement():
    out = []
    for n in (12, 24, 48):
        case = cases((n,), (4.0,), (0.1,), (n // 3,))[0]
        report = full(case)[0]
        out.append(dict(n=n, **report["diagnostics"]))
    if not all(
        np.all(np.diff([row[k] for row in out]) < 0) for k in ("velocity_l2_error", "pressure_l2_error")
    ):
        raise ValueError(f"Manufactured convergence check failed: {out}")
    return out


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    d = design()
    if (root / "design.json").exists():
        if json.loads((root / "design.json").read_text()) != d:
            raise ValueError("Changed study protocol")
    else:
        save(root / "design.json", d)
        save(root / "versions.json", versions("pyamg"))
    if not (root / "verification.json").exists():
        save(root / "verification.json", refinement())
    order = np.random.default_rng(SEED + 71).permutation(len(d["train"]))
    records = {}
    for j, idx in enumerate(order, 1):
        if time() >= d["stop_epoch"] - 45:
            raise SystemExit("Study deadline")
        path = root / f"label-{idx:03}.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            record = collect(d["train"][idx], int(idx))
            save(path, record)
        if record["case"] != d["train"][idx]:
            raise ValueError("Label checkpoint mismatch")
        records[int(idx)] = record
        print("labels", j, len(order), flush=True)
    ordered = [records[i] for i in sorted(records)]
    ratios = []
    for record in ordered:
        savings = sum(np.median(r["seconds"][BASE]) * (1 - min(r["cost_ratio"])) for r in record["rows"])
        ratios.append(1 - savings / np.median(record["base_wall"]))
    if min(ratios) <= 0:
        raise ValueError("Replay estimate inconsistent with full case wall")
    save(
        root / "oracle.json", dict(estimated_oracle_wall_reduction=float(1 - np.exp(np.mean(np.log(ratios)))))
    )
    sizes = sorted({r["case"]["cfg"]["cells"] for r in ordered})
    folds = {}
    for n in sizes:
        fold = root / f"cv-except-{n}"
        fold.mkdir(exist_ok=True)
        if not (fold / "frozen.json").exists():
            store_models(fold, fit([x for r in ordered if r["case"]["cfg"]["cells"] != n for x in r["rows"]]))
        folds[n] = fold
    measured = {}
    for j, idx in enumerate(order, 1):
        case = d["train"][idx]
        measured[int(idx)] = evaluate(
            case,
            folds[case["cfg"]["cells"]],
            root / f"cv-wall-{idx:03}.json",
            SEED + 72,
            int(idx),
            d["stop_epoch"],
        )
        print("training cases with honest OOF full timings", j, len(order), flush=True)
    cv = score([measured[i] for i in sorted(measured)])
    save(root / "cv-summary.json", cv)
    print("CV", cv, flush=True)
    if cv["run_test"]:
        fold = root / "final"
        fold.mkdir(exist_ok=True)
        if not (fold / "frozen.json").exists():
            store_models(fold, fit([x for r in ordered for x in r["rows"]]))
        tests = [
            evaluate(c, fold, root / f"test-{i:03}.json", SEED + 74, i, d["stop_epoch"])
            for i, c in enumerate(d["heldout"])
        ]
        save(root / "heldout-summary.json", score(tests))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)

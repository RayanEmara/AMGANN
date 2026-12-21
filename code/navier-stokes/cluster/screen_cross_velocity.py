"""Training-only screen for a causal transfer from same-step u into the v initial guess."""
import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmark_large_device import checkpoint
from ns_amg import fem
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions


MODES = ("warm", "own", "lagged", "current")
CASES = ((64, .10, 1, 1), (80, .25, 2, 1), (96, .035, 1, 2), (112, .50, 3, 2))


def config(n, nu, k, l):
    return Config(cells=n, viscosity=nu, x_waves=k, y_waves=l, dt=.00016,
                  steps=20, warm_start=True, rtol=1e-9)


def protocol():
    return {
        "cases": [asdict(config(*case)) for case in CASES], "arms": MODES, "rounds": 4,
        "structure": "PyAMG structured Q2/Q1, both roles at .5; all solves use usual CG and projection checks. Each arm performs identical unmodified physical integration.",
        "design": "Training-only screening. One untimed readiness block plus four paired Williams rounds per case. Baseline uses original warm extrapolation. u and pressure use original warm prediction in all arms. Own minimizes v residual over last two v warm-start errors. Coupled arms add one u warm-start error and its causally learned pointwise transfer to v. Current uses same-step converged u, lagged uses previous step u. Both use only earlier observed u/v pairs to estimate the same transfer map. No geometry, analytic fields, or stored reference trajectory in predictor.",
        "heads": "Full-system residual-minimizing coefficients provide attainable performance inside this basis; more elaborate predictions should not be trained without a material advantage. Require >=10% improvement in geometric v relative residual, >=5% fewer v iterations and >=2% faster geometric full wall time than both own and lagged controls to expand; report warm comparison separately.",
        "seed": 71425, "versions": versions("pyamg"),
    }


class VelocityRecords(AMGSolver):
    """Add per-component iteration counts to the ordinary solver summary."""
    def summary(self):
        return {**super().summary(), "iterations_in_order": [s["iterations"] for s in self.records]}


class PairWarmStart:
    def __init__(self, mode):
        self.mode = mode
        self.solutions = {c: deque(maxlen=2) for c in ("u", "v", "p")}
        self.previous_pairs = deque(maxlen=3)
        self.v_history = deque(maxlen=2)
        self.current_u = None
        self.pending_guess = {}
        self.residual_ratios = []

    def bind(self, discretization, role, matrix):
        if role == "velocity":
            self.matrix = matrix

    def warm(self, component):
        h = self.solutions[component]
        return 2*h[-1] - h[-2] if len(h) == 2 else h[-1] if h else None

    def transfer(self, innovation):
        if not self.previous_pairs:
            return None
        numer = np.zeros_like(innovation)
        denom = np.zeros_like(innovation)
        # Normalize each prior pair by a common RMS for that step. This avoids
        # letting the first startup solve dominate all subsequent transfers.
        for u, v in self.previous_pairs:
            scalar = max(np.dot(u, u)/u.size, 1e-40)
            numer += (u*v)/scalar
            denom += (u*u)/scalar
        return innovation*numer/(denom + .01*len(self.previous_pairs))

    def predict(self, component, rhs):
        warm = self.warm(component)
        if component == "p":
            return warm
        self.pending_guess[component] = warm
        if component == "u":
            return warm
        directions = list(self.v_history)
        if self.mode in ("current", "lagged"):
            innovation = self.current_u if self.mode == "current" else (
                self.previous_pairs[-1][0] if self.previous_pairs else None)
            if innovation is not None:
                directions.append((innovation, self.matrix @ innovation))
                mapped = self.transfer(innovation)
                if mapped is not None:
                    directions.append((mapped, self.matrix @ mapped))
        if not directions:
            self.residual_ratios.append(1.)
            return warm
        residual = rhs if warm is None else rhs - self.matrix @ warm
        vectors, images = zip(*directions)
        images = np.column_stack(images)
        scales = np.linalg.norm(images, axis=0)
        scales[scales < 1e-30] = 1.
        images /= scales
        gram = images.T @ images
        w, axes = np.linalg.eigh(gram)
        use = w > max(w[-1]*1e-12, 1e-15)
        subspace = axes[:, use]
        weights = subspace @ ((subspace.T @ (images.T @ residual))/w[use])
        self.residual_ratios.append(float(np.linalg.norm(residual-images@weights)
                                          / max(np.linalg.norm(residual), 1e-30)))
        correction = sum((v * (a/s) for v, a, s in zip(vectors, weights, scales)),
                         start=np.zeros_like(rhs))
        return correction if warm is None else warm + correction

    def observe(self, component, rhs, solution):
        self.solutions[component].append(solution)
        if component == "p":
            return
        guess = self.pending_guess.pop(component)
        delta = solution if guess is None else solution - guess
        if component == "u":
            self.current_u = delta
            return
        self.v_history.append((delta, self.matrix@delta))
        if self.mode in ("current","lagged"):
            self.previous_pairs.append((self.current_u, delta))
        self.current_u = None


def measure(c, mode):
    start = perf_counter()
    policy = None if mode == "warm" else PairWarmStart(mode)
    with patch.object(fem, "AMGSolver", VelocityRecords):
        r, fields, _ = fem.simulate(c, "pyamg", structured=True, guess_policy=policy,
                                    preconditioner_factory=policy.bind if policy else None)
    seconds = perf_counter() - start
    counts = r["linear"]["velocity"]["iterations_in_order"]
    assert len(counts) == 2*c.steps and r["linear"]["velocity"]["theta"] == .5
    record = {"seconds": seconds, "u_iterations": sum(counts[::2]), "v_iterations": sum(counts[1::2]),
              "linear": r["linear"], "diagnostics": r["diagnostics"],
              "v_residual_ratios": policy.residual_ratios if policy is not None else [1.]*c.steps}
    if max(d["weak_divergence"] for d in r["diagnostics"])>1e-8:
        raise ValueError("Weak divergence disagreement")
    return record, {k:fields[k] for k in ("u","v","p")}


def run_group(c, order):
    measured = {mode:measure(c,mode) for mode in order}
    baseline = measured["warm"][1]
    runs = {}
    for mode, (record, field) in measured.items():
        differences = {k:float(np.max(np.abs(a-baseline[k]))) for k,a in field.items()}
        if not np.isfinite(list(differences.values())).all() or max(differences["u"], differences["v"])>1e-6 or differences["p"]>1e-5:
            raise RuntimeError(f"Field mismatch {mode}: {differences}")
        for a,b in zip(record["diagnostics"], measured["warm"][0]["diagnostics"]):
            if any(abs(a[k]-b[k])>1e-5 for k in ("velocity_l2_error","pressure_l2_error","kinetic_energy","divergence_l2")):
                raise RuntimeError("Diagnostic mismatch")
        runs[mode] = {**record, "field_differences": differences}
    return {"order":order,"runs":runs}


def summary(cases):
    stats = {}
    for m in MODES:
        walls, residuals, counts = [], [], []
        for case in cases:
            runs = [r["runs"][m] for r in case["rounds"]]
            walls.append(float(np.median([r["seconds"] for r in runs])))
            residuals.append(float(np.exp(np.mean(np.log(np.maximum([r["v_residual_ratios"] for r in runs], 1e-12))))))
            counts.append(float(np.median([r["v_iterations"] for r in runs])))
        stats[m] = {"case_seconds":walls,"case_residual_ratios":residuals,"case_v_iterations":counts,
                    "geometric_seconds":float(np.exp(np.mean(np.log(walls)))),
                    "geometric_residual":float(np.exp(np.mean(np.log(residuals)))),
                    "v_iterations":sum(counts)}
    x = stats["current"]
    comparisons = {m:{k:x[k]/stats[m][k] for k in ("geometric_seconds","geometric_residual","v_iterations")}
                   for m in MODES if m!="current"}
    passed=all(comparisons[m]["geometric_seconds"]<=.98 and comparisons[m]["geometric_residual"]<=.9
               and comparisons[m]["v_iterations"]<=.95 for m in ("own","lagged"))
    return {"modes":stats,"current_over_controls":comparisons,"expand":passed}


def main(output):
    out = new_directory(output)
    design = protocol()
    checkpoint(out/"design.json",design)
    rng = np.random.default_rng(design["seed"])
    cases = []
    for i, raw in enumerate(design["cases"]):
        c = Config(**raw)
        case = {"config":raw,"warmup":run_group(c,list(MODES)),"rounds":[]}
        f = out/f"case-{i}.json"
        checkpoint(f,case)
        perm = rng.permutation(MODES)
        for offset in rng.permutation(4):
            order = perm[(np.array([0,1,3,2])+offset)%4].tolist()
            case["rounds"].append(run_group(c,order))
            checkpoint(f,case)
        cases.append(case)
        print("Completed", i+1, raw["cells"], summary(cases)["current_over_controls"],flush=True)
    checkpoint(out/"summary.json",summary(cases))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

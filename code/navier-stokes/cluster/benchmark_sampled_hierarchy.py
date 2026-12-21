"""Time frozen hierarchy policies with a matched sampled velocity correction on six new cases."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import ROLES, settings
from benchmark_hierarchy import ACTIONS, checkpoint, study_design
from benchmark_hierarchy_followup import ANCHOR, HASHES, choice, freeze, sha, validate_fields
from benchmark_selector import VelocitySelector
from ns_amg import velocity_polynomial
from ns_amg.fem import Config, simulate
from ns_amg.linear import BoomerChoice, SolverChoice
from ns_amg.pipeline import new_directory, versions


ARMS = ("fixed", "sampled_fixed", "sampled_anchor", "sampled_rule", "sampled_knn", "sampled_ann")
SELECTORS = dict(zip(ARMS, ("fixed", "fixed", "anchor_pair", "rule", "knn", "ann")))
PRIMARY = "sampled_ann"
SEED = 48520
CORRECTION_SHA256 = "d58fd1a831276007b694904c7d55a807e1c2d20cdd4a9d8558c4ce487f1b3133"


def protocol(smoke=False):
    configs = []
    for i, n in enumerate((7, 11) if smoke else (108, 172)):
        for j, g in enumerate((0.0, 1.0, 2.0)):
            odd = (i + j) % 2
            configs.append(
                asdict(
                    replace(settings(n, g, (0.04, 0.12)[odd], 3 if smoke else 24), x_waves=1 + odd, y_waves=1)
                )
            )
    order = np.random.default_rng(SEED).permutation(len(configs))
    return dict(
        cases=[configs[i] for i in order],
        arms=list(ARMS),
        primary=PRIMARY,
        backend="pyamg" if smoke else "petsc-cuda",
        cpu_smoke=smoke,
        smoke_hierarchy_mapping="Scalar thresholds only; PyAMG does not implement the GPU hierarchy options.",
        train_job="38392",
        source_sha256=HASHES,
        correction_job="38365",
        correction_sha256=CORRECTION_SHA256,
        actions=study_design()[2]["actions"],
        matched_sampled_arms=list(ARMS[1:]),
        fixed_anchor=ANCHOR,
        initial_seed=SEED,
        confirmation_seed=SEED + 1,
        matched_correction="Original CPU 512-row sampled least-squares polynomial; identical for all arms except plain warm .5.",
        timing="Actual perf_counter time including model/table loading, decision, host correction, transfers, solver setup and solution. "
        "One readiness run per arm/case followed by six randomized Williams rounds, six complete simulations per round.",
        estimand="Equal-case geometric mean of ratios of six-run median wall times. Primary combined gain versus ordinary warm .5; "
        "isolate hierarchy ANN contribution against every arm with the same sampled correction. Report paired wins "
        "and number of strictly distinct selected hierarchy pairs. Identical actions cannot support neural attribution.",
        evidence="Require >=10% lower total runtime than warm .5, lower runtime than every matched control, at least one different "
        "hierarchy pair vs every matched control, and a positive lower 5th-percentile bound on savings vs best matched "
        "control under paired case/round bootstrap. Independent confirmation repeats all six in a new allocation.",
    )


def orders(seed, index):
    rng = np.random.default_rng([seed, index])
    perm = rng.permutation(ARMS)
    return [perm[(np.array([0, 1, 5, 2, 4, 3]) + off) % 6].tolist() for off in rng.permutation(6)]


def measure(cfg, arm, out, controls, backend):
    start = perf_counter()
    selector = SELECTORS[arm]
    model = None
    if selector == "ann":
        model = VelocitySelector(out / "model.npz")
    elif selector == "knn":
        with np.load(out / "knn.npz", allow_pickle=False) as saved:
            model = dict(saved)
    load_seconds = perf_counter() - start if model is not None else 0.0
    picks = dict.fromkeys(ROLES, 0)

    def select(a, role, horizon):
        idx = choice(selector, cfg, role, controls, model)
        picks[role] = idx
        action = ACTIONS[idx]
        return action.theta if backend == "pyamg" and isinstance(action, SolverChoice) else action

    poly = velocity_polynomial.VelocityPolynomial("sampled") if arm != "fixed" else None
    report, fields, _ = simulate(
        cfg,
        backend,
        None if selector == "fixed" else select,
        structured=True,
        guess_policy=poly,
        preconditioner_factory=poly.bind if poly else None,
    )
    elapsed = perf_counter() - start
    for role, count in (("velocity", 2 * cfg.steps), ("pressure", cfg.steps + 1)):
        op = report["linear"][role]
        action = ACTIONS[picks[role]]
        expected = action.theta if isinstance(action, SolverChoice) else action
        if (
            op["solves"] != count
            or op["theta"] != expected
            or not np.isfinite(op["max_relative_residual"])
            or op["iterations"] < 0
        ):
            raise ValueError(f"Wrong solve count/action or failed residual check for {role}")
        if backend == "petsc-cuda":
            if (op["preconditioner"], op.get("matrix_type"), op.get("vector_type")) != (
                "hypre",
                "seqaijcusparse",
                "seqcuda",
            ):
                raise ValueError("GPU/HYPRE execution is required for both systems")
            if op.get("hierarchy_options") != (
                action.options() if isinstance(action, BoomerChoice) else None
            ):
                raise ValueError(f"Wrong hierarchy for {role}")
    if not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid end-to-end time")
    return dict(
        seconds=elapsed,
        load_seconds=load_seconds,
        selection_seconds=report["selection_seconds"],
        correction="sampled" if poly else "none",
        action_indices=picks,
        linear=report["linear"],
        final_diagnostics=report["diagnostics"][-1],
    ), {k: fields[k] for k in ("u", "v", "p")}


def paired_round(cfg, order, out, controls, backend):
    runs, fields = {}, {}
    for arm in order:
        try:
            runs[arm], fields[arm] = measure(cfg, arm, out, controls, backend)
        except RuntimeError as exc:
            if arm == "fixed" or not str(exc).startswith("CG failed"):
                raise
            runs[arm] = {"failure": str(exc)}
    for arm in fields:
        try:
            validate_fields(runs, {"fixed": fields["fixed"], arm: fields[arm]})
        except RuntimeError as exc:
            runs[arm]["failure"] = str(exc)
    return dict(order=order, runs=runs)


def summarize(cases, allocation, smoke):
    seconds = np.full((len(cases), 6, len(ARMS)), np.nan)
    active = np.full((len(cases), len(ARMS), 2), -1)
    summaries = []
    for i, c in enumerate(cases):
        for j, row in enumerate(c["rounds"]):
            for k, arm in enumerate(ARMS):
                run = row["runs"][arm]
                if "failure" not in run:
                    seconds[i, j, k] = run["seconds"]
                    picked = [run["action_indices"][role] for role in ROLES]
                    if np.all(active[i, k] >= 0) and not np.array_equal(picked, active[i, k]):
                        raise ValueError("Frozen action changed within case")
                    active[i, k] = picked
        median = np.median(seconds[i], axis=0)
        valid = np.isfinite(median)
        summaries.append(
            dict(
                config=c["config"],
                medians={a: float(median[k]) if valid[k] else None for k, a in enumerate(ARMS)},
                ann_pair_wins={
                    a: int((seconds[i, :, -1] < seconds[i, :, k]).sum()) for k, a in enumerate(ARMS[:-1])
                },
                failures={a: int(np.isnan(seconds[i, :, k]).sum()) for k, a in enumerate(ARMS)},
                actions={a: active[i, k].tolist() for k, a in enumerate(ARMS)},
            )
        )
    med = np.median(seconds, axis=1)
    valid = np.isfinite(med).all(axis=0)
    ratios = {
        a: float(np.exp(np.mean(np.log(med[:, -1] / med[:, k])))) if valid[k] and valid[-1] else None
        for k, a in enumerate(ARMS[:-1])
    }
    distinct = {
        a: int(np.any(active[:, k] != active[:, -1], axis=1).sum()) if valid[k] and valid[-1] else None
        for k, a in enumerate(ARMS[1:-1], start=1)
    }
    matched = range(1, len(ARMS) - 1)
    lower = None
    if valid.all():
        rng = np.random.default_rng(4312)
        idx = rng.integers(len(cases), size=(3000, len(cases), 1))
        rnd = rng.integers(6, size=(3000, len(cases), 6))
        values = np.median(seconds[idx, rnd], axis=2)
        geo = np.exp(np.log(values[:, :, :-1] / values[:, :, [-1]]).mean(axis=1))
        lower = float(np.quantile(1 - 1 / geo[:, list(matched)].min(axis=1), 0.05))
    return dict(
        allocation=allocation,
        cpu_smoke=smoke,
        cases=summaries,
        ann_over_control_wall_ratios=ratios,
        different_action_pairs=distinct,
        matched_lower_5_savings=lower,
        criterion_met=(
            None
            if smoke
            else bool(
                valid.all()
                and ratios["fixed"] <= 0.9
                and all(ratios[ARMS[k]] < 1 and distinct[ARMS[k]] > 0 for k in matched)
                and lower > 0
            )
        ),
    )


def run(source, output, smoke=False, confirm=None):
    allocation = os.environ.get("NS_ALLOCATION", "local")
    if not smoke and allocation == "local":
        raise ValueError("Production requires a cluster allocation")
    design = protocol(smoke)
    if sha(Path(velocity_polynomial.__file__)) != CORRECTION_SHA256:
        raise ValueError("Sampled velocity implementation differs from the preregistered version")
    if confirm:
        previous = json.loads((confirm / "summary.json").read_text())
        if (
            json.loads((confirm / "design.json").read_text()) != design
            or len(previous["cases"]) != 6
            or previous["allocation"] == allocation
            or output.resolve().is_relative_to(confirm.resolve())
        ):
            raise ValueError("Confirmation requires a complete matching study from a separate allocation")
    out = new_directory(output)
    checkpoint(out / "design.json", design)
    controls = freeze(source, out)
    seed = design["confirmation_seed"] if confirm else design["initial_seed"]
    provenance = dict(
        allocation=allocation,
        training_source=os.environ.get("NS_SOURCE_PATH", str(source)),
        confirmation_source=os.environ.get("NS_CONFIRM_PATH", str(confirm)) if confirm else None,
        confirmed_allocation=previous["allocation"] if confirm else None,
        evaluation_seed=seed,
        source_sha256=HASHES,
        knn_sha256=sha(out / "knn.npz"),
        versions=versions(design["backend"]),
    )
    if confirm and provenance["knn_sha256"] != json.loads((confirm / "run.json").read_text())["knn_sha256"]:
        raise ValueError("Frozen neighbor differs from original benchmark")
    checkpoint(out / "run.json", provenance)
    cases = []
    for i, raw in enumerate(design["cases"]):
        cfg = Config(**raw)
        schedule = orders(seed, i)
        ready = paired_round(cfg, list(ARMS), out, controls, design["backend"])
        packet = dict(allocation=allocation, config=raw, orders=schedule, readiness=ready, rounds=[])
        path = out / f"case-{i}-{cfg.cells}-grading{cfg.wall_grading:g}.json"
        checkpoint(path, packet)
        for j, order in enumerate(schedule):
            row = paired_round(cfg, order, out, controls, design["backend"])
            packet["rounds"].append(row)
            checkpoint(path, packet)
            print("case", i + 1, "of", len(design["cases"]), "round", j + 1, "of", len(schedule), flush=True)
        cases.append(packet)
    checkpoint(out / "summary.json", summarize(cases, allocation, smoke))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--confirm", type=Path, help="Complete previous measurements directory")
    args = parser.parse_args()
    run(args.source, args.output, args.cpu_smoke, args.confirm)

"""Frozen hybrid solver extrapolation on four physical cases previously timed in 38402."""
import argparse
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

import benchmark_hybrid_tensor as hybrid
import benchmark_large_device as large
from benchmark_hierarchy_followup import HASHES, choice, freeze, validate_fields
from ns_amg import device_polynomial, direct_pressure, velocity_polynomial
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions


ARMS = ("fixed", "tensor", "sampled_fixed", "sampled_knn", "device_table", "device_chebyshev",
        "device_least_squares", "device_ann")
NATIVE = ARMS[4:]
SEED = 41183
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
IMPLEMENTATIONS = {"device_polynomial.py": "08ed69d122640ec18e0507b9825a47e50aeae4a9dc80351f7cc9bcb24a59e640",
                   "velocity_polynomial.py": hybrid.CORRECTION_SHA256,
                   "direct_pressure.py": "295759d0555d179210ca68a84581cdb4236b5a6958ae08f8aa86eca7eae3c0f2"}


def orders(seed):
    """Two reverse pairs per case. Across four cases each position occurs twice per arm."""
    rng = np.random.default_rng(seed)
    names = rng.permutation(ARMS)
    base = np.array([0, 1, 7, 2, 6, 3, 5, 4])
    assignments = []
    for i in range(4):
        offsets = [i, (i+1) % 4]
        rng.shuffle(offsets)
        pair = [names[(base+j+4*rng.integers(2)) % 8].tolist() for j in offsets]
        assignments.append([pair[0], pair[1], pair[1][::-1], pair[0][::-1]])
    return assignments


def protocol(smoke=False):
    original = large.protocol(smoke)
    return {"physical_source_job": "38402", "hierarchy_source_job": "38392", "polynomial_source_job": "38365",
            "cases": original["cases"], "arms": list(ARMS), "rounds": 4, "backend": original["backend"],
            "smoke": smoke, "primary_seed": SEED, "confirmation_seed": SEED+1,
            "hierarchy_sha256": HASHES, "polynomial_sha256": large.SOURCE_HASHES,
            "implementation_sha256": IMPLEMENTATIONS,
            "scope": "Frozen-model extrapolation; these four physical cases already ran with GPU pressure in 38402.",
            "controls": "fixed is all-GPU AMG .5; all others solve pressure directly on the host by certified fast "
                        "diagonalization. tensor uses warm .5 velocity, sampled_fixed and sampled_knn use host "
                        "sampled residual corrections with .5 and 38392's 4-neighbor selected hierarchy. "
                        "All device methods share .5 GPU velocity and the same three-direction polynomial basis. "
                        "device_least_squares fits its coefficients to the true full current residual with 38365's ridge.",
            "timing": "One complete excluded readiness per arm and case, four measured full simulations per arm and "
                      "case in two reversed pairs. Every arm occupies every position exactly twice across the suite. "
                      "Include model loading, features/coefficient selection, setup, transfers, all corrections, "
                      "linear solves, true residuals, physics, diagnostics and cleanup.",
            "analysis": "Within each measured round divide full wall times. Take four-ratio median per case, then "
                        "geometric mean across all four cases. Show all individual ratios and absolute times. "
                        "Only four rounds; paired bootstrap is descriptive. Direct tensor pressure has no NN.",
            "neural_criterion": "Practical benefit vs original separately. Require ANN lower vs tensor warm and every "
                                "same-pressure control, >=10% lower than fixed, positive lower 5% paired bootstrap "
                                "saving vs strongest conventional comparator, then independent allocation confirmation.",
            "cpu_mapping": original["smoke_mapping"] if smoke else None}


def measure(cfg, arm, out, controls, backend):
    if arm not in NATIVE:
        result, fields = hybrid.measure(cfg, arm, out, controls, backend)
        result["correction_execution"] = "host" if arm.startswith("sampled") else None
        return result, fields
    start = perf_counter()
    policy = large.choose_policy(arm, out/"polynomial.npz", backend)
    load_seconds = perf_counter()-start if arm in ("device_ann", "device_table") else 0.
    try:
        report, fields, _ = simulate(cfg, backend, structured=True, guess_policy=policy,
            preconditioner_factory=policy.bind, direct_pressure_factory=direct_pressure.TensorPressureSolver)
        if backend == "petsc-cuda":
            types = sorted({v.getType() for v in policy.vectors})
            if types != ["seqcuda"]:
                raise RuntimeError(f"Native polynomial vector types {types}")
        else:
            types = []
        coeff = None if arm == "device_least_squares" else policy.coefficients
    finally:
        if hasattr(policy, "close"):
            policy.close()
    elapsed = perf_counter()-start
    v, p = (report["linear"][k] for k in ("velocity", "pressure"))
    if (not np.isfinite(elapsed) or elapsed <= 0 or v["solves"] != 2*cfg.steps or v["theta"] != .5
            or not np.isfinite(v["max_relative_residual"])):
        raise RuntimeError("Original warm .5 velocity, solve counts and checked residual are required")
    if backend == "petsc-cuda" and (v["preconditioner"],v["matrix_type"],v["vector_type"]) != (
            "hypre", "seqaijcusparse", "seqcuda"):
        raise RuntimeError("Unexpected GPU implementation")
    if (p["solves"] != cfg.steps+1 or p["method"] != "direct-tensor" or p["execution"] != "host-cpu"
            or p["preconditioner"] is not None or p["iterations"] != 0 or p["direct_applications"] < p["solves"]
            or not 0 <= p["max_tolerance_ratio"] <= 1):
        raise RuntimeError("Direct CPU pressure did not certify the original pinned Schur system")
    return {"seconds": elapsed, "load_seconds": load_seconds, "velocity_action_index": 0,
            "velocity_execution": backend, "pressure_execution": "host-cpu-direct-tensor",
            "velocity_correction": arm, "correction_execution": "petsc-cuda" if types else "host-smoke",
            "correction_vector_types": types, "coefficients": None if coeff is None else np.asarray(coeff).tolist(),
            "selection_seconds": report["selection_seconds"], "assembly_seconds": report["assembly_seconds"],
            "linear": report["linear"], "diagnostics": report["diagnostics"]}, {k: fields[k] for k in ("u","v","p")}


def paired(cfg, order, out, controls, backend):
    runs, fields = {}, {}
    for arm in order:
        runs[arm], fields[arm] = measure(cfg, arm, out, controls, backend)
    validate_fields(runs, fields)
    for arm, result in runs.items():
        if len(result["diagnostics"]) != cfg.steps:
            raise RuntimeError(f"Incomplete trajectory for {arm}")
        for d, ref in zip(result["diagnostics"], runs["fixed"]["diagnostics"]):
            if not np.isfinite(list(d.values())).all() or d["weak_divergence"] > 1e-8 or d["cfl"] > .5:
                raise RuntimeError(f"Physical diagnostic failed for {arm}")
            for key in ("velocity_l2_error", "pressure_l2_error", "kinetic_energy", "divergence_l2"):
                if abs(d[key]-ref[key]) > 1e-5:
                    raise RuntimeError(f"{arm} changed {key}")
    return {"order": order, "runs": runs}


def summarize(cases, allocation, smoke):
    times = np.asarray([[[r["runs"][arm]["seconds"] for arm in ARMS] for r in c["rounds"]] for c in cases])
    if times.shape != (4,4,8) or not np.isfinite(times).all() or times.min() <= 0:
        raise ValueError("Summary requires all four checked rounds for all four cases")
    # Pair inside the same round before taking the per-case median.
    within = times[:,:,:,None]/times[:,:,None,:]
    ratios = np.median(within, axis=1)
    aggregate = np.exp(np.mean(np.log(ratios), axis=0))
    rng = np.random.default_rng(74915)
    sizes = rng.integers(4, size=(4000,4,1))
    rounds = rng.integers(4, size=(4000,4,4))
    ann_draws = np.median(within[sizes,rounds,-1,:-1], axis=2)
    mean_draws = np.exp(np.mean(np.log(ann_draws), axis=1))
    lower = float(np.quantile(1.-np.max(mean_draws, axis=1), .05))
    per_case = []
    for i,c in enumerate(cases):
        actions = [r["runs"]["sampled_knn"]["velocity_action_index"] for r in [c["readiness"],*c["rounds"]]]
        if len(set(actions)) != 1:
            raise RuntimeError("Frozen hierarchy action changed")
        per_case.append({"config": c["config"], "knn_velocity_action": int(actions[0]),
                         "median_seconds": dict(zip(ARMS, np.median(times[i],axis=0))),
                         "ann_paired_ratios": {a: within[i,:,-1,j].tolist() for j,a in enumerate(ARMS[:-1])},
                         "ann_median_paired_ratios": dict(zip(ARMS[:-1], ratios[i,-1,:-1])),
                         "tensor_median_paired_ratio_to_fixed": float(ratios[i,1,0])})
    return {"allocation": allocation, "smoke": smoke, "rounds_per_case": 4, "cases": per_case,
            "geomean_paired_over_stock": dict(zip(ARMS,aggregate[:,0])),
            "geomean_paired_over_tensor_warm": dict(zip(ARMS,aggregate[:,1])),
            "ann_geomean_paired_over_controls": dict(zip(ARMS[:-1],aggregate[-1,:-1])),
            "ann_lower_5_descriptive_savings_vs_strongest": lower,
            "neural_criterion_met": None if smoke else bool(lower > 0 and np.max(aggregate[-1,:-1]) < 1
                                                                and aggregate[-1,0] <= .90)}


def run(output, hierarchy_source, poly_source, smoke=False, confirm=None):
    allocation = os.environ.get("NS_ALLOCATION", "local")
    if not smoke and allocation == "local":
        raise ValueError("Production requires a GPU allocation")
    if any(output.resolve().is_relative_to(path.resolve()) for path in
           [hierarchy_source, poly_source, *([confirm] if confirm else [])]):
        raise ValueError("Use a new output folder outside all source folders")
    for module in (direct_pressure,device_polynomial,velocity_polynomial):
        f = Path(module.__file__)
        if large.sha(f) != IMPLEMENTATIONS[f.name]:
            raise ValueError(f"Frozen implementation changed: {f.name}")
    for name, expected in large.SOURCE_HASHES.items():
        if large.sha(poly_source/name) != expected:
            raise ValueError(f"38365 frozen artifact changed: {name}")
    out = new_directory(output)
    controls = freeze(hierarchy_source, out)
    shutil.copyfile(poly_source/"polynomial.npz", out/"polynomial.npz")
    if large.sha(out/"polynomial.npz") != large.SOURCE_HASHES["polynomial.npz"]:
        raise ValueError("Model copy checksum mismatch")
    design = protocol(smoke)
    seed = SEED + int(confirm is not None)
    frozen_knn = hybrid.load_policy(out, "knn")
    selected = [choice("knn",Config(**cfg),"velocity",controls,frozen_knn) for cfg in design["cases"]]
    runinfo = {"allocation": allocation, "seed": seed, "phase": "confirmation" if confirm else "primary",
               "design_sha256": large.digest(design), "neighbor_sha256": large.sha(out/"knn.npz"),
               "expected_velocity_knn_indices": selected, "versions": versions(design["backend"]),
               "host_cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
               "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
               "stop_epoch": os.environ.get("NS_STOP_EPOCH")}
    if confirm:
        prior = large.read_checkpoint(confirm/"run.json")
        prev = large.read_checkpoint(confirm/"summary.json")
        if (large.read_checkpoint(confirm/"design.json") != design or prior["phase"] != "primary"
                or prior["seed"] != SEED or prev["rounds_per_case"] != 4
                or [c["config"] for c in prev["cases"]] != design["cases"]
                or prev["allocation"] != prior["allocation"] or prev["allocation"] == allocation
                or prior["neighbor_sha256"] != runinfo["neighbor_sha256"]
                or prior["expected_velocity_knn_indices"] != selected):
            raise ValueError("Confirmation needs a complete matching primary on an independent allocation")
        runinfo.update({"confirmed_allocation": prev["allocation"], "primary_summary_sha256": large.sha(confirm/"summary.json")})
    large.checkpoint(out/"design.json", design)
    sequences = orders(seed)
    runinfo["sequences"] = sequences
    large.checkpoint(out/"run.json", runinfo)
    cases = []
    for i,raw in enumerate(design["cases"]):
        cfg = Config(**raw)
        file = out/f"case-{i}-{cfg.cells}-nu{cfg.viscosity:g}.json"
        rng = np.random.default_rng([seed,i,9])
        packet = {"config": raw, "rounds": [], "orders": sequences[i], "allocation": allocation,
                  "readiness": paired(cfg,rng.permutation(ARMS).tolist(),out,controls,design["backend"])}
        if packet["readiness"]["runs"]["sampled_knn"]["velocity_action_index"] != selected[i]:
            raise RuntimeError("Readiness hierarchy choice differs from preregistered choice")
        large.checkpoint(file,packet)
        for j,order in enumerate(sequences[i]):
            packet["rounds"].append(paired(cfg,order,out,controls,design["backend"]))
            large.checkpoint(file,packet)
            print(f"case {i+1}/4, cells {cfg.cells}, viscosity {cfg.viscosity:g}, round {j+1}/4 completed",flush=True)
        cases.append(packet)
    large.checkpoint(out/"summary.json",summarize(cases,allocation,smoke))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--hierarchy-source",type=Path,default=CHECKPOINTS/"graded-hierarchy")
    parser.add_argument("--poly-source",type=Path,default=CHECKPOINTS/"velocity-polynomial")
    parser.add_argument("--cpu-smoke",action="store_true")
    parser.add_argument("--confirm-from",type=Path)
    args = parser.parse_args()
    run(args.output,args.hierarchy_source,args.poly_source,args.cpu_smoke,args.confirm_from)

"""Fit a CUDA-specific threshold-only ANN and test it on unseen warped Q2/Q1 meshes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from benchmark_graded import fit_controls
from benchmark_selector import train
from benchmark_warped_thresholds import (
    BASE, MODES, ROLES, THRESHOLDS, balanced_orders, cases, collect, fit_neighbors, paired_round,
    policy, save, simulate_case, study_design,
)
from ns_amg.pipeline import new_directory, versions


ARTIFACTS = ("model.npz", "controls.json", "neighbors.npz")


def protocol(profile):
    d = study_design()
    d.pop("headroom_screen")
    smoke = profile == "cpu-smoke"
    d.update(profile=profile, backend="pyamg" if smoke else "petsc-cuda",
             train=cases((5, 8) if smoke else (24, 42, 64, 88),
                         (.12, .82) if smoke else (.12, .48, .82), (.01, .3)),
             test=cases((7,) if smoke else (52, 76), (.28,) if smoke else (.28, .66),
                        (.035,) if smoke else (.035, .23)),
             label_repeats=1 if smoke else 3, evaluation_rounds=10,
             seed=2127, evaluation_seed=3904, confirmation_seed=3905,
             labels="Backend-specific warm trajectory replays; one warm-up per threshold and role before timing",
             measurement="All held-out cases; fixed, constant, stump, neighbor, ANN; five-arm Williams design plus reverse")
    if smoke:
        for c in d["train"] + d["test"]:
            c["config"]["steps"] = 3
    return json.loads(json.dumps(d))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_checkpoint(path, payload):
    save(path, {"payload": payload, "sha256": digest(payload)})


def read_checkpoint(path, expected):
    packet = read_json(path)
    row = packet["payload"]
    if digest(row) != packet["sha256"] or any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Checkpoint checksum or identity mismatch: {path}")
    return row


def audit_device(linear, backend):
    if set(linear) != set(ROLES):
        raise ValueError("Missing velocity/pressure device record")
    if backend == "petsc-cuda":
        for op in linear.values():
            if (op.get("matrix_type") != "seqaijcusparse" or op.get("vector_type") != "seqcuda"
                    or op.get("preconditioner") != "hypre" or op.get("theta") not in THRESHOLDS):
                raise ValueError("Checkpoint lacks verified CUDA/HYPRE execution")


def check_record(record, case, d):
    if (record["case"] != case or [r["role"] for r in record["roles"]] != list(ROLES)
            or record["geometry"]["minimum_singular_bound"] <= 0 or not 0 <= record["cfl_bound"] <= .5):
        raise ValueError("Invalid training case or geometry")
    audit_device(record["capture_linear"], d["backend"])
    for r in record["roles"]:
        if ({k: r[k] for k in case} != case or r["split"] != "train" or np.shape(r["features"]) != (10,)
                or not np.isfinite(r["features"]).all() or len(r["seconds"]) != len(THRESHOLDS)):
            raise ValueError("Invalid training timing row")
        failures = {int(k) for k in r["failures"]}
        if BASE in failures or not failures.issubset(range(len(THRESHOLDS))):
            raise ValueError("Invalid failed action or missing baseline")
        for i, values in enumerate(r["seconds"]):
            t = np.asarray(values)
            if (t.ndim != 1 or len(t) > d["label_repeats"] or (i not in failures and len(t) != d["label_repeats"])
                    or not np.isfinite(t).all() or (t <= 0).any()):
                raise ValueError("Invalid training timing samples")
        costs = [100. if i in failures else np.median(t)/np.median(r["seconds"][BASE])
                 for i, t in enumerate(r["seconds"])]
        if not np.allclose(costs, r["cost_ratio"], rtol=1e-12, atol=0):
            raise ValueError("Training cost ratios differ from recorded timings")


def check_rounds(rows, orders, backend):
    if len(rows) > len(orders):
        raise ValueError("Unexpected extra evaluation rounds")
    for row, order in zip(rows, orders):
        if row["order"] != order or set(row["runs"]) != set(MODES) or "allocation" not in row:
            raise ValueError("Incomplete or unbalanced evaluation checkpoint")
        for mode, report in row["runs"].items():
            if "failure" in report:
                if mode == "fixed":
                    raise ValueError("Unusable fixed reference")
                continue
            audit_device(report["linear"], backend)
            diff = report["field_differences"]
            if (not np.isfinite(report["seconds"]) or report["seconds"] <= 0
                    or not np.isfinite([diff[k] for k in ("u", "v", "p")]).all()
                    or max(diff["u"], diff["v"]) > 1e-6 or diff["p"] > 1e-5):
                raise ValueError("Invalid measured time or numerical agreement")


def freeze(out, source, labels_digest, rows):
    frozen_file = source / "frozen.json" if source else None
    if frozen_file is not None and frozen_file.is_file():
        manifest = read_json(frozen_file)
        if manifest["labels_sha256"] != labels_digest or set(manifest["files"]) != set(ARTIFACTS):
            raise ValueError("Frozen selector does not match these labels")
        for name in ARTIFACTS:
            path = source / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
                raise ValueError(f"Frozen artifact checksum mismatch: {name}")
            tmp = out / (name + ".tmp")
            shutil.copyfile(path, tmp)
            tmp.replace(out / name)
    else:
        tmp = train(rows, out, "staging-model.npz")
        tmp.replace(out / "model.npz")
        save(out / "controls.json", fit_controls(rows))
        tmp = out / "staging-neighbors.npz"
        np.savez(tmp, **fit_neighbors(rows))
        tmp.replace(out / "neighbors.npz")
        manifest = {"labels_sha256": labels_digest, "files": {
            name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ARTIFACTS}}
    save(out / "frozen.json", manifest)
    return digest(manifest)


def fit_archived(source, output):
    """Fit the threshold policies on a workstation using measured CUDA training labels."""
    design = protocol("cluster")
    original = read_json(source / "design.json")
    if original["protocol"] != design:
        raise ValueError("Expected training measurements from the warped GPU study")
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose an output directory outside the original archive")
    design_hash = digest(design)
    labels = []
    for i, case in enumerate(design["train"]):
        name = f"label-{i:03}.json"
        packet = read_checkpoint(source / name, {"design": design_hash, "kind": "label", "case": case})
        check_record(packet["record"], case, design)
        labels.append((name, packet))
    rows = [row for _, packet in labels for row in packet["record"]["roles"]]
    out = new_directory(output)
    start = perf_counter()
    frozen_digest = freeze(out, None, digest(rows), rows)
    fit_seconds = perf_counter() - start
    import torch
    for name, packet in labels:
        write_checkpoint(out / name, packet)
    save(out / "design.json", original)
    save(out / "run.json", {"allocation": "workstation-fit", "operation": "fit-archived",
                            "evaluation_seed": design["evaluation_seed"]})
    report = {"physical_training_cases": len(labels), "role_examples": len(rows),
              "label_backend": design["backend"], "fit_device": "cpu", "torch_version": str(torch.__version__),
              "fit_seconds_including_export": fit_seconds, "frozen_digest": frozen_digest}
    save(out / "training.json", report)
    return report


def summarize(case, rows):
    medians, failures, wins = {}, {}, {}
    for mode in MODES:
        failures[mode] = sum("failure" in row["runs"][mode] for row in rows)
        medians[mode] = None if failures[mode] else float(np.median([r["runs"][mode]["seconds"] for r in rows]))
        if mode != "ann":
            wins[mode] = sum("failure" not in r["runs"][mode] and "failure" not in r["runs"]["ann"]
                             and r["runs"]["ann"]["seconds"] < r["runs"][mode]["seconds"] for r in rows)
    return {"case": case, "rounds": len(rows), "allocation": rows[0]["allocation"], "medians": medians, "failed_runs": failures, "ann_pair_wins": wins}


def frozen_scaling(source, output):
    """Time the original five frozen policies across both ends of the larger mesh range."""
    allocation = os.environ.get("NS_ALLOCATION", "local")
    source_run = read_json(source / "run.json")
    if (allocation in ("local", source_run["allocation"])
            or read_json(source / "design.json")["protocol"] != protocol("cluster")):
        raise ValueError("Scaling requires the original CUDA experiment and a fresh GPU allocation")
    manifest = read_json(source/"frozen.json")
    if digest(manifest) != "6d875cea516e799e339adb10a3769ba78bfcbcc6265041be859fd4bd92870f53":
        raise ValueError("Expected the frozen model and controls from the original warped GPU experiment")
    out = new_directory(output)
    frozen = freeze(out, source, manifest["labels_sha256"], [])
    controls = read_json(out/"controls.json")
    seed = 17867
    targets = cases((104, 200), (.28, .66), (.035, .23))
    targets = [targets[i] for i in np.random.default_rng(seed).permutation(len(targets))]
    save(out/"design.json", {"cases":targets, "seed":seed, "arms":MODES, "rounds":5, "allocation":allocation,
         "frozen_digest":frozen, "versions":versions("petsc-cuda"), "source_allocation":source_run["allocation"],
         "gpu_driver":os.environ.get("NS_GPU_PROFILE"), "image_sha256":os.environ.get("NS_IMAGE_SHA256"),
         "prior_information":"Frozen decisions were checked on 104/152/200 before timing. At 104 and 200 the ANN, constant and stump pick the same pair in every case. This measures practical threshold savings and selector overhead.",
         "timing":"One full readiness per arm followed by five rounds balancing each method in every position. Include mesh setup, model loading, feature extraction, inference, residual-checked solves and diagnostics."})
    summaries = []
    for i, case in enumerate(targets):
        orders = balanced_orders(np.random.default_rng([seed,i]))[:5]
        readiness = paired_round(case, list(MODES), out, controls, "petsc-cuda", report_cg_failures=True)
        readiness["allocation"] = allocation
        check_rounds([readiness], [list(MODES)], "petsc-cuda")
        rows = []
        for j, order in enumerate(orders):
            row = paired_round(case, order, out, controls, "petsc-cuda", report_cg_failures=True)
            row["allocation"] = allocation
            rows.append(row)
            check_rounds(rows, orders, "petsc-cuda")
            save(out/f"case-{i}.json", {"case":case,"readiness":readiness,"rounds":rows})
            print("case",i+1,"of",len(targets),"round",j+1,"of",len(orders),flush=True)
        summary = summarize(case, rows)
        summary["readiness_failures"] = {m: readiness["runs"][m]["failure"] for m in MODES
                                         if "failure" in readiness["runs"][m]}
        summary["thresholds"] = {m: [readiness["runs"][m]["linear"][role]["theta"] for role in ROLES]
                                 for m in MODES if "linear" in readiness["runs"][m]}
        summaries.append(summary)
    gains = {}
    for mode in MODES:
        if any(s["failed_runs"][mode] or mode in s["readiness_failures"] for s in summaries):
            gains[mode] = None
            continue
        ratio = np.array([s["medians"][mode]/s["medians"]["fixed"] for s in summaries])
        gains[mode] = {"mean":float(np.mean(1-ratio)),"median":float(np.median(1-ratio)),
                       "geometric":float(1-np.exp(np.log(ratio).mean()))}
    save(out/"held-out-summary.json", {"case_weighted_reduction_vs_fixed":gains,"cases":summaries,"frozen_digest":frozen})
    return gains


def run(out, *, profile="cluster", resume=None, confirm=None, source_name=None):
    if resume and confirm:
        raise ValueError("Select one source operation")
    source = resume or confirm
    if source and out.resolve().is_relative_to(source.resolve()):
        raise ValueError("New run must be outside the original checkpoint")
    d = protocol(profile)
    design_hash = digest(d)
    backend = d["backend"]
    if source and read_json(source / "design.json")["protocol"] != d:
        raise ValueError("Source design/profile differs from this experiment")
    if confirm and not (source / "frozen.json").is_file():
        raise ValueError("Confirmation requires a frozen selector and its training labels")
    seed = d["confirmation_seed"] if confirm else d["evaluation_seed"]
    source_run = read_json(source / "run.json") if source and (source / "run.json").is_file() else {}
    if resume and source_run:
        seed = source_run["evaluation_seed"]
        if seed not in (d["evaluation_seed"], d["confirmation_seed"]):
            raise ValueError("Unknown source evaluation seed")
    allocation = os.environ.get("NS_ALLOCATION", os.environ.get("PBS_JOBID", "local"))
    if backend == "petsc-cuda" and seed == d["confirmation_seed"] and allocation == source_run.get("allocation"):
        raise ValueError("Independent GPU confirmation requires a fresh allocation")
    out = new_directory(out)
    runtime = versions(backend)
    hardware_software = {"backend": backend, "versions": runtime,
                         "gpu_driver": os.environ.get("NS_GPU_PROFILE"),
                         "container_sha256": os.environ.get("NS_IMAGE_SHA256")}
    # Old/incomplete profiles may still supply labels or a frozen selector, but
    # their evaluation timings cannot be combined with a new allocation.
    verified = backend == "pyamg" or all((hardware_software["gpu_driver"], hardware_software["container_sha256"]))
    reuse_cases = bool(resume and verified and seed == d["evaluation_seed"] and
                       source_run.get("hardware_software") == hardware_software)
    save(out / "design.json", {"protocol": d, "versions": runtime})
    save(out / "run.json", {"evaluation_seed": seed, "allocation": allocation, "hardware_software": hardware_software,
         "operation": "confirm" if confirm else ("resume" if resume else "train"),
         "source": source_name or (str(source) if source else None)})
    count_recovered = 0
    reports = {}
    label_started = perf_counter()
    for i in np.random.default_rng(d["seed"]).permutation(len(d["train"])):
        i = int(i)
        case = d["train"][i]
        name = f"label-{i:03}.json"
        header = {"design": design_hash, "kind": "label", "case": case}
        if source and (source/name).is_file():
            payload = read_checkpoint(source/name, header)
            count_recovered += 1
        else:
            if confirm:
                raise ValueError("Frozen confirmation is missing original training evidence")
            # Independent case seeds preserve action schedules across PBS walltime cuts.
            r = collect(case, np.random.default_rng([d["seed"], i]), backend=backend, repeats=d["label_repeats"])
            payload = {**header, "allocation": allocation, "hardware_software": hardware_software, "record": r}
        check_record(payload["record"], case, d)
        write_checkpoint(out/name, payload)
        reports[i] = payload["record"]
        print("labels", len(reports), "/", len(d["train"]), "from", payload["allocation"], flush=True)
    rows = [r for i in sorted(reports) for r in reports[i]["roles"]]
    frozen_digest = freeze(out, source, digest(rows), rows)
    save(out / "training.json", {"recovered_cases": count_recovered, "total_cases": len(reports),
         "seconds_this_allocation": perf_counter() - label_started, "frozen_digest": frozen_digest})
    controls = read_json(out / "controls.json")
    summaries = []
    recovered_tests = []
    for i, case in enumerate(d["test"]):
        name = f"test-{i:03}.json"
        orders = balanced_orders(np.random.default_rng([seed, i]))
        header = {"design": design_hash, "kind": "evaluation", "case": case,
                  "frozen": frozen_digest, "evaluation_seed": seed}
        rows = []
        if reuse_cases and (source/name).is_file():
            prior = read_checkpoint(source/name, header)
            previous = prior["rounds"]
            check_rounds(previous, orders, backend)
            if len(previous) == len(orders) and prior.get("hardware_software") == hardware_software:
                allocations = {r["allocation"] for r in previous}
                if len(allocations) != 1:
                    raise ValueError("Cannot reuse a case with mixed-allocation timings")
                rows = previous
                recovered_tests.append({"case_index": i, "allocation": previous[0]["allocation"]})
                write_checkpoint(out/name, prior)
        if len(rows) < len(orders):
            for m in MODES:
                try:
                    simulate_case(case, policy(m, out, controls), backend=backend)
                except RuntimeError as exc:
                    if m == "fixed" or not str(exc).startswith("CG failed"):
                        raise
        for j in range(len(rows), len(orders)):
            row = paired_round(case, orders[j], out, controls, backend, report_cg_failures=True)
            row["allocation"] = allocation
            rows.append(row)
            check_rounds(rows, orders, backend)
            write_checkpoint(out/name, {**header, "hardware_software": hardware_software, "rounds": rows})
            print("test", i+1, "/", len(d["test"]), "round", j+1, "/", len(orders), flush=True)
        summaries.append(summarize(case, rows))
    gains = {}
    for mode in MODES:
        if any(s["failed_runs"][mode] for s in summaries):
            gains[mode] = None
        else:
            gains[mode] = float(1 - np.exp(np.mean(np.log([s["medians"][mode]/s["medians"]["fixed"] for s in summaries]))))
    save(out / "held-out-summary.json", {"case_weighted_reduction_vs_fixed": gains, "cases": summaries,
                                         "frozen_digest": frozen_digest, "recovered_complete_tests": recovered_tests})
    return gains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("cluster", "cpu-smoke"), default="cluster")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path, help="Reuse complete compatible training/evaluation cases; rerun interrupted paired cases")
    group.add_argument("--confirm", type=Path, help="Independently time all test cases with the source's frozen selectors")
    group.add_argument("--larger-from", type=Path, help="Time frozen 38397 selectors on eight larger warped cases")
    group.add_argument("--fit-from", type=Path, help="Fit locally from archived warped CUDA training labels")
    parser.add_argument("--source-name")
    args = parser.parse_args()
    if args.fit_from:
        print(fit_archived(args.fit_from, args.output))
    elif args.larger_from:
        print(frozen_scaling(args.larger_from, args.output))
    else:
        print(run(args.output, profile=args.profile, resume=args.resume, confirm=args.confirm,
                  source_name=args.source_name))

"""Independent targeted replication of a post-hoc scalar-threshold observation in 38397."""

import argparse
from dataclasses import asdict, replace
import hashlib
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from benchmark_hierarchy_followup import validate_fields
from benchmark_warped_gpu import audit_device, check_record, digest, protocol, read_checkpoint, read_json
from benchmark_warped_thresholds import ROLES, cases, policy, save, simulate_case
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, versions


ARMS = ("fixed", "constant", "stump", "neighbor", "ann", "hardcoded")
SEED = 74556
FROZEN_HASH = "3c5e3b7fc75998eb87525a9f59328e7bfb40a5282d256cb0bc923d712567311b"


def preregistration(smoke=False):
    items = []
    for i, n in enumerate((7, 6, 8) if smoke else (52, 46, 58)):
        case = cases((n,), (0.28,), (0.035,))[0]
        if smoke:
            case["config"] = asdict(replace(Config(**case["config"]), steps=2))
        items.append(
            dict(
                group="posthoc_anchor_replication" if i == 0 else "fresh_neighbor",
                case=case,
                blocks=2 if i == 0 else 1,
            )
        )
    return dict(
        source_job=38397,
        frozen_file_sha256=FROZEN_HASH,
        seed=SEED,
        cases=items,
        arms=list(ARMS),
        backend="pyamg" if smoke else "petsc-cuda",
        smoke=smoke,
        hardcoded=dict(velocity=0.3, pressure=0.3),
        motivation="52×52 was selected after inspecting the original eight held-out cases: the ANN differed "
        "from its learned constant only there. The historical medians give no prespecified discovery. "
        "46×46 and 58×58 were fixed without inspecting their predictions or timings.",
        timing="One complete warmup per arm/case. Two independently randomized six-round Williams blocks "
        "at the anchor, then one block on each fresh size. Original warm 24-step trajectories, "
        "rtol 1e-9; include all model and control loading, feature extraction, inference, setup and solves.",
        primary="At the anchor report the paired median ANN/control wall ratio and paired wins separately versus "
        "the learned constant and stump, alongside ratios of arm medians and hard-coded .3/.3. "
        "Report identical choices explicitly. Speed differences at identical choices are not neural algorithmic gains.",
        fresh="Report the same comparisons on BOTH adjacent sizes regardless of choices, plus their equal-case "
        "geometric ratios. Do not pool with the anchor or 38397. No reruns to improve results.",
        fields="Original CUDA/HYPRE/device check, conservative physical CFL and weak divergence, plus matched "
        "max field differences ≤1e-6 velocity, 1e-5 pressure. Any numerical failure disqualifies that arm's comparison.",
    )


def archive(source, out):
    if hashlib.sha256((source / "frozen.json").read_bytes()).hexdigest() != FROZEN_HASH:
        raise ValueError("Frozen manifest differs from 38397")
    manifest = read_json(source / "frozen.json")
    original = protocol("cluster")
    if read_json(source / "design.json")["protocol"] != original:
        raise ValueError("Original design differs")
    roles = []
    for i, c in enumerate(original["train"]):
        packet = read_checkpoint(
            source / f"label-{i:03}.json", {"kind": "label", "design": digest(original), "case": c}
        )
        check_record(packet["record"], c, original)
        roles.extend(packet["record"]["roles"])
    if digest(roles) != manifest["labels_sha256"]:
        raise ValueError("Training evidence differs from frozen manifest")
    for name, expected in manifest["files"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen {name} differs")
        shutil.copyfile(source / name, out / name)
    shutil.copyfile(source / "frozen.json", out / "frozen.json")


def orders(case_index, block):
    rng = np.random.default_rng([SEED, case_index, block])
    perm = rng.permutation(ARMS)
    return [perm[(np.array([0, 1, 5, 2, 4, 3]) + i) % 6].tolist() for i in rng.permutation(6)]


def measure(arm, case, out, backend):
    start = perf_counter()
    controls = read_json(out / "controls.json") if arm in ("constant", "stump") else None
    if arm == "hardcoded":

        def builder(cfg, geometry):
            return lambda matrix, role, horizon: 0.3

    else:
        builder = policy(arm, out, controls)
    report, fields, _ = simulate_case(case, builder, backend=backend)
    report["seconds"] = perf_counter() - start
    audit_device(report["linear"], backend)
    for role in ROLES:
        op = report["linear"][role]
        expected = 2 * case["config"]["steps"] if role == "velocity" else case["config"]["steps"] + 1
        if op["solves"] != expected or not np.isfinite(op["max_relative_residual"]):
            raise ValueError("Invalid physical solve count or residual")
    report["pair"] = [report["linear"][role]["theta"] for role in ROLES]
    return report, {k: fields[k] for k in ("u", "v", "p")}


def round_of(case, order, out, backend):
    runs, fields = {}, {}
    for arm in order:
        try:
            runs[arm], fields[arm] = measure(arm, case, out, backend)
        except RuntimeError as e:
            if arm == "fixed" or not str(e).startswith("CG failed"):
                raise
            runs[arm] = {"failure": str(e)}
    for arm in fields:
        try:
            validate_fields(runs, {"fixed": fields["fixed"], arm: fields[arm]})
        except RuntimeError as e:
            runs[arm]["failure"] = str(e)
    return dict(order=order, runs=runs)


def summarize(entry, rows):
    reference = entry["ready"]["runs"]
    stats = {}
    for a in ARMS:
        runs = [r["runs"][a] for r in rows]
        if "failure" in reference[a] or any("failure" in r for r in runs):
            stats[a] = dict(failed=True)
            continue
        if any(r["pair"] != reference[a]["pair"] for r in runs):
            raise ValueError("Frozen selector changed action between runs")
        times = np.array([r["seconds"] for r in runs])
        if not (np.isfinite(times).all() and (times > 0).all()):
            raise ValueError("Invalid end-to-end times")
        stats[a] = dict(failed=False, thresholds=reference[a]["pair"], median_seconds=float(np.median(times)))
    comparisons = {}
    if not stats["ann"]["failed"]:
        ann = np.array([r["runs"]["ann"]["seconds"] for r in rows])
        for a in ARMS:
            if a == "ann" or stats[a]["failed"]:
                continue
            control = np.array([r["runs"][a]["seconds"] for r in rows])
            ratio = ann / control
            comparisons[a] = dict(
                identical_actions=stats[a]["thresholds"] == stats["ann"]["thresholds"],
                ann_over_control_ratio_of_medians=float(np.median(ann) / np.median(control)),
                median_paired_ratio=float(np.median(ratio)),
                paired_wins=int(np.sum(ann < control)),
                paired_ties=int(np.sum(ann == control)),
                paired_ratios=ratio.tolist(),
                median_paired_seconds_saved=float(np.median(control - ann)),
            )
    return dict(case=entry["case"], group=entry["group"], rounds=len(rows), stats=stats, ann_vs=comparisons)


def run(source, output, smoke=False):
    allocation = os.environ.get("NS_ALLOCATION", "local")
    if not smoke and (allocation == "local" or allocation.split(".")[0] == "38397"):
        raise ValueError("A separate, identified GPU allocation is required")
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be outside original archive")
    out = new_directory(output)
    d = preregistration(smoke)
    save(out / "design.json", d)
    archive(source, out)
    save(
        out / "run.json",
        dict(
            allocation=allocation,
            versions=versions(d["backend"]),
            seed=SEED,
            source=str(source),
            source_frozen_sha256=FROZEN_HASH,
            stop_epoch=os.environ.get("NS_STOP_EPOCH"),
        ),
    )
    finished = []
    for i, spec in enumerate(d["cases"]):
        case = spec["case"]
        plans = [orders(i, b) for b in range(spec["blocks"])]
        ready = round_of(case, list(ARMS), out, d["backend"])
        if i == 0 and not smoke:
            if ready["runs"]["ann"].get("pair") != [0.3, 0.3] or ready["runs"]["constant"].get("pair") == [
                0.3,
                0.3,
            ]:
                raise ValueError("Frozen anchor decision differs from original")
        packet = dict(
            case=case, group=spec["group"], allocation=allocation, orders=plans, ready=ready, rounds=[]
        )
        target = out / f"case-{i}-{case['config']['cells']}.json"
        save(target, packet)
        for b, plan in enumerate(plans, 1):
            for j, order in enumerate(plan, 1):
                row = round_of(case, order, out, d["backend"])
                row.update(block=b, position=j)
                packet["rounds"].append(row)
                save(target, packet)
                print("case", i + 1, "block", b, "round", j, flush=True)
            save(out / f"block-{i}-{b}.json", summarize(packet, packet["rounds"][-6:]))
        summary = summarize(packet, packet["rounds"])
        save(out / f"summary-case-{i}.json", summary)
        finished.append(summary)
    fresh = {}
    for a in ARMS:
        if a != "ann" and all(a in s["ann_vs"] for s in finished[1:]):
            fresh[a] = float(
                np.exp(
                    np.mean(
                        [np.log(s["ann_vs"][a]["ann_over_control_ratio_of_medians"]) for s in finished[1:]]
                    )
                )
            )
    save(
        out / "summary.json",
        dict(
            allocation=allocation,
            anchor=finished[0],
            neighbors=finished[1:],
            fresh_ann_over_control_ratio_of_medians=fresh,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints/warped-threshold"
    )
    p.add_argument("--cpu-smoke", action="store_true")
    a = p.parse_args()
    run(a.source, a.output, a.cpu_smoke)

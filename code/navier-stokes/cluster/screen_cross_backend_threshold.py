"""Training-only transfer of PyAMG threshold costs to NVIDIA/HYPRE on warped Q2/Q1 meshes."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmark_graded import fit_controls
from benchmark_warped_gpu import check_record, digest, protocol, read_checkpoint
from benchmark_warped_thresholds import BASE, ROLES, THRESHOLDS, save, study_design
from ns_amg.pipeline import new_directory


PLAN = {
    "datasets": "Original 36 warped PyAMG training cases and 24 CUDA/HYPRE training cases from 38397 only. Six identical actions "
    "and original 10 graph/context features. Never read observed test cases. Abort for mismatched physics/features/action grids.",
    "folds": "Hold out one entire GPU training mesh size (24/42/64/88) per fold, both roles, every viscosity/warp. "
    "CPU meshes 18/30/45/66 must be disjoint from every GPU mesh. Verify full physical-case identifiers.",
    "target_budget": "Main: all 18 GPU cases in each training fold. Prespecified scarce tier: nine of those, selecting one viscosity "
    "for each mesh/warp by parity of the ranks of mesh and warp within the fold. Same labels for all matched methods.",
    "models": "Original 8-unit tanh cost MLP, seed 7, 300 full-batch Adam .01 updates, smooth-L1 loss on log cost ratios. "
    "All arms restart Adam at step 150. GPU-only G/G, CPU-only C/C, transfer C/G. GPU-only and C/G both normalize using only "
    "the fold's GPU training inputs, and C/C normalizes using only CPU training inputs. No warm- or fine-tune-rate search.",
    "controls": "Fixed warm .5, per-role train-optimal target constant and single split, per-role target ridge and CPU+target pooled ridge "
    "in log-cost space, fitted on identical features normalized by the target fold; pooling includes a backend intercept "
    "and gives CPU/GPU equal total weight. Ridge penalty .01 on mean squared loss, exempt intercepts.",
    "endpoint": "Target-role relative replay cost and geometric mean GPU wall ratio from measured cost deltas/median complete warm .5 wall. "
    "No inference added; the result is an optimistic proxy. Per-size gains and hierarchical 5th/95th-percentile paired bootstrap "
    "for transfer vs target-only, with four size groups. Also report same-label optimum and per-role two-block selection "
    "scored on a third repeat, averaging the three rotations.",
}


def read_sources(cpu_dir, gpu_dir):
    cpu_file = cpu_dir / "labels.json"
    cpu_design = study_design()
    cpu = json.loads(cpu_file.read_text())
    gpu_design = protocol("cluster")
    for key in ("thresholds", "quadrature", "map"):
        if list(cpu_design[key]) != list(gpu_design[key]):
            raise ValueError(f"Different {key}")
    if len(cpu) != 36 or {digest(r["case"]) for r in cpu} != {digest(c) for c in cpu_design["train"]}:
        raise ValueError("Unexpected CPU training rows")
    gpu = []
    key = digest(gpu_design)
    hashes = {"cpu_labels_sha256": hashlib.sha256(cpu_file.read_bytes()).hexdigest(), "gpu_labels_sha256": []}
    for i, case in enumerate(gpu_design["train"]):
        path = gpu_dir / f"label-{i:03}.json"
        packet = read_checkpoint(path, {"kind": "label", "design": key, "case": case})
        check_record(packet["record"], case, gpu_design)
        gpu.append(packet["record"])
        hashes["gpu_labels_sha256"].append(hashlib.sha256(path.read_bytes()).hexdigest())
    for data, repeats in ((gpu, 3), (cpu, 6)):
        for record in data:
            case = record["case"]
            cfg = case["config"]
            if not (
                cfg["warm_start"]
                and cfg["steps"] == 24
                and cfg["rtol"] == 1e-9
                and np.isclose(cfg["dt"], 0.0025 / cfg["cells"])
            ):
                raise ValueError("Unmatched PDE time setup")
            if [r["role"] for r in record["roles"]] != list(ROLES):
                raise ValueError("Missing role")
            for row in record["roles"]:
                times = np.asarray(row["seconds"])
                if (
                    row["split"] != "train"
                    or row["config"] != cfg
                    or row["strength"] != case["strength"]
                    or len(row["features"]) != 10
                    or not np.isfinite(row["features"]).all()
                    or row["failures"]
                    or times.shape != (6, repeats)
                    or (times <= 0).any()
                    or not np.isfinite(times).all()
                ):
                    raise ValueError("Invalid role inputs")
                costs = np.median(times, axis=1)
                np.testing.assert_allclose(costs / costs[BASE], row["cost_ratio"])
    if {r["case"]["config"]["cells"] for r in cpu} & {r["case"]["config"]["cells"] for r in gpu}:
        raise ValueError("Mesh leakage across backend folds")
    return cpu, gpu, hashes


def xy(records):
    rows = [r for record in records for r in record["roles"]]
    return np.asarray([r["features"] for r in rows]), np.log(np.asarray([r["cost_ratio"] for r in rows]))


def fit_mlp(first, second, reference):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(7)
    ref, _ = xy(reference)
    mean = ref.mean(axis=0)
    scale = np.maximum(ref.std(axis=0), 1e-6)
    model = nn.Sequential(nn.Linear(ref.shape[1], 8), nn.Tanh(), nn.Linear(8, 6))
    for data in (first, second):
        x, y = xy(data)
        x = torch.tensor((x - mean) / scale, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(150):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x), y)
            loss.backward()
            opt.step()
    w1, b1, w2, b2 = [w.detach().numpy().copy() for w in model.parameters()]
    return lambda x: np.tanh((x - mean) / scale @ w1.T + b1) @ w2.T + b2


def fit_ridge(source, target, role):
    def role_xy(data):
        rows = [r for record in data for r in record["roles"] if r["role"] == role]
        return np.array([r["features"] for r in rows]), np.log([r["cost_ratio"] for r in rows])

    x0, _ = role_xy(target)
    mean, scale = x0.mean(0), np.maximum(x0.std(0), 1e-6)

    def design(x, is_cpu):
        a = np.c_[np.ones(len(x)), (x - mean) / scale]
        return np.c_[a, np.full(len(x), float(is_cpu))] if source is not None else a

    mats = []
    rhs = []
    domains = [(target, False)] if source is None else [(target, False), (source, True)]
    for data, cpu in domains:
        x, y = role_xy(data)
        norm = np.sqrt(len(data) * len(domains))
        mats.append(design(x, cpu) / norm)
        rhs.append(y / norm)
    a, y = np.concatenate(mats), np.concatenate(rhs)
    penalty = np.eye(a.shape[1]) * 0.01
    penalty[0, 0] = 0
    if source is not None:
        penalty[-1, -1] = 0
    w = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return lambda x: (design(np.atleast_2d(x), False) @ w)[0]


def predict_fold(cpu, target, held, cpu_model):
    gpu_model = fit_mlp(target, target, target)
    transfer = fit_mlp(cpu, target, target)
    rules = fit_controls([r for c in target for r in c["roles"]])
    ridge = {r: fit_ridge(None, target, r) for r in ROLES}
    pooled = {r: fit_ridge(cpu, target, r) for r in ROLES}
    records = []
    for c in held:
        wall = float(np.median(c["baseline_seconds"]))
        delta = {}
        decisions = {}
        role_ratios = {}
        for row in c["roles"]:
            r = row["role"]
            x = np.array(row["features"])
            times = np.array(row["seconds"])
            med = np.median(times, axis=1)
            col, cut, lo, hi = rules[r]["rule"]
            choices = dict(
                fixed=BASE,
                constant=rules[r]["constant"],
                rule=lo if x[col] <= cut else hi,
                cpu_only=int(cpu_model(x).argmin()),
                gpu_only=int(gpu_model(x).argmin()),
                cpu_then_gpu=int(transfer(x).argmin()),
                gpu_ridge=int(ridge[r](x).argmin()),
                pooled_ridge=int(pooled[r](x).argmin()),
                oracle=int(med.argmin()),
            )
            decisions[r] = {k: THRESHOLDS[j] for k, j in choices.items()}
            role_ratios[r] = {name: float(med[j] / med[BASE]) for name, j in choices.items()}
            for name, j in choices.items():
                delta[name] = delta.get(name, 0.0) + med[j] - med[BASE]
            picks = [int(np.median(np.delete(times, j, axis=1), axis=1).argmin()) for j in range(3)]
            changes = [times[i, j] - times[BASE, j] for j, i in enumerate(picks)]
            delta["two_repeat_calibration"] = delta.get("two_repeat_calibration", 0.0) + np.mean(changes)
            role_ratios[r]["two_repeat_calibration"] = float(1 + np.mean(changes) / med[BASE])
        ratios = {k: float(1 + v / wall) for k, v in delta.items()}
        if not all(np.isfinite(v) and v > 0 for v in ratios.values()):
            raise ValueError("Unstable replay reconstruction")
        records.append(dict(case=c["case"], wall_ratios=ratios, role_ratios=role_ratios, decisions=decisions))
    return records


def summary(records):
    methods = list(records[0]["wall_ratios"])
    log = np.log([[r["wall_ratios"][m] for m in methods] for r in records])

    def savings(a):
        return dict(zip(methods, (1 - np.exp(a.mean(0))).tolist()))

    sizes = np.array([r["case"]["config"]["cells"] for r in records])
    groups = np.stack([np.flatnonzero(sizes == n) for n in sorted(set(sizes))])
    rng = np.random.default_rng(6112)
    idx = groups[
        rng.integers(len(groups), size=(4000, len(groups), 1)),
        rng.integers(groups.shape[1], size=(4000, *groups.shape)),
    ]
    gains = 1 - np.exp(
        (log[:, methods.index("cpu_then_gpu")] - log[:, methods.index("gpu_only")])[idx].mean(axis=(1, 2))
    )
    return dict(
        full_wall_savings=savings(log),
        per_mesh_wall_savings={str(n): savings(log[sizes == n]) for n in sorted(set(sizes))},
        role_replay_savings={
            role: savings(np.log([[r["role_ratios"][role][m] for m in methods] for r in records]))
            for role in ROLES
        },
        transfer_vs_gpu_only=float(
            1 - np.exp(np.mean(log[:, methods.index("cpu_then_gpu")] - log[:, methods.index("gpu_only")]))
        ),
        transfer_vs_gpu_only_5_95=np.quantile(gains, [0.05, 0.95]).tolist(),
    )


def run(cpu_path, gpu_path, output):
    out = new_directory(output)
    save(out / "design.json", PLAN)
    cpu, gpu, hashes = read_sources(cpu_path, gpu_path)
    save(out / "inputs.json", hashes)
    cpu_model = fit_mlp(cpu, cpu, cpu)
    sizes = sorted({r["case"]["config"]["cells"] for r in gpu})
    for tier in ("full", "half"):
        results = []
        for n in sizes:
            train = [q for q in gpu if q["case"]["config"]["cells"] != n]
            held = [q for q in gpu if q["case"]["config"]["cells"] == n]
            if tier == "half":
                ns = sorted({q["case"]["config"]["cells"] for q in train})
                warp = sorted({q["case"]["strength"] for q in train})
                nus = sorted({q["case"]["config"]["viscosity"] for q in train})
                train = [
                    q
                    for q in train
                    if q["case"]["config"]["viscosity"]
                    == nus[(ns.index(q["case"]["config"]["cells"]) + warp.index(q["case"]["strength"])) % 2]
                ]
            results.extend(predict_fold(cpu, train, held, cpu_model))
        result = summary(results)
        save(out / f"{tier}.json", dict(summary=result, records=results))
        print(tier, result["full_wall_savings"], result["transfer_vs_gpu_only_5_95"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cpu_source", type=Path)
    p.add_argument("gpu_source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.cpu_source, a.gpu_source, a.output)

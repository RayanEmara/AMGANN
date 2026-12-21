"""Frozen model and validation protocol for the combined graded and warped mesh study."""

import hashlib

import numpy as np

from benchmark_graded import fit_controls
from benchmark_mixed_mesh import (
    BASE,
    MODES,
    ROLES,
    SEED,
    THRESHOLDS,
    features,
    read,
    run_case,
    save,
    stop_if_late,
)


def train_forest(x, y, seed):
    """32 bootstrap CART regressors on log costs. Node arrays enable batched prediction."""
    rng = np.random.default_rng(seed)
    n, p = x.shape
    columns = np.zeros((32, 63), dtype=np.int32)
    cuts = np.zeros((32, 63))
    values = np.zeros((32, 63, y.shape[1]))
    leaf = np.ones((32, 63), dtype=bool)

    def split(tree, index, ids, depth):
        costs = y[ids]
        values[tree, index] = costs.mean(axis=0)
        if depth == 5 or len(ids) < 8:
            return
        best = None
        for col in rng.choice(p, max(1, int(np.sqrt(p))), replace=False):
            order = np.argsort(x[ids, col], kind="stable")
            ids_sorted = ids[order]
            v = x[ids_sorted, col]
            centers = np.arange(4, len(v) - 3)
            centers = centers[v[centers - 1] < v[centers]]
            if not len(centers):
                continue
            sums = np.cumsum(y[ids_sorted], axis=0)
            left = sums[centers - 1]
            right = sums[-1] - left
            scores = (left**2).sum(axis=1) / centers + (right**2).sum(axis=1) / (len(v) - centers)
            j = int(scores.argmax())
            if best is None or scores[j] > best[0]:
                i = centers[j]
                best = (scores[j], col, 0.5 * (v[i - 1] + v[i]), ids_sorted[:i], ids_sorted[i:])
        if best is not None:
            _, col, cut, left, right = best
            columns[tree, index], cuts[tree, index], leaf[tree, index] = col, cut, False
            split(tree, 2 * index + 1, left, depth + 1)
            split(tree, 2 * index + 2, right, depth + 1)

    for t in range(len(columns)):
        split(t, 0, rng.integers(n, size=n), 0)
    return dict(columns=columns, cuts=cuts, leaf=leaf, values=values)


def train_nn(x, y, seed):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 2e-4)
    xx = torch.tensor((x - mean) / scale, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.float32)
    layers = nn.Sequential(
        nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, y.shape[1])
    )
    skip = nn.Linear(x.shape[1], y.shape[1], bias=False)
    opt = torch.optim.AdamW([*layers.parameters(), *skip.parameters()], lr=0.006, weight_decay=0.004)
    ii, jj = np.triu_indices(y.shape[1], k=1)
    dy = yy[:, ii] - yy[:, jj]
    for _ in range(300):
        pred = layers(xx) + skip(xx)
        pred = pred - pred[:, BASE : BASE + 1]
        dp = pred[:, ii] - pred[:, jj]
        cost = F.smooth_l1_loss(pred, yy, beta=0.1)
        gap = F.smooth_l1_loss(dp, dy, beta=0.1)
        rank = (F.softplus(-6 * dy.sign() * dp) * dy.abs().clamp(max=1)).mean()
        loss = (cost + gap) / 2 + 0.15 * rank
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(
        mean=mean,
        scale=scale,
        skip=skip.weight.detach().numpy(),
        **{k: v.detach().numpy() for k, v in zip(("w1", "b1", "w2", "b2", "w3", "b3"), layers.parameters())},
    )


def fit(rows):
    controls = fit_controls(rows)
    models = {m: {} for m in MODES[1:]}
    for rid, role in enumerate(ROLES):
        selected = [r for r in rows if r["role"] == role]
        x = np.asarray([r["features"] for r in selected])
        cost = np.asarray([r["cost_ratio"] for r in selected])
        models["constant"][role] = {"value": np.asarray(controls[role]["constant"])}
        models["rule"][role] = {"rule": np.asarray(controls[role]["rule"])}
        models["knn"][role] = {"x": x, "scale": np.maximum(x.std(axis=0), 1e-4), "cost": cost}
        models["forest"][role] = train_forest(x, np.log(cost), SEED + rid)
        models["ann"][role] = train_nn(x, np.log(cost), SEED + rid)
    return models


def pick(mode, x, m):
    if mode == "constant":
        return int(m["value"])
    if mode == "rule":
        col, cut, left, right = m["rule"]
        return int(left if x[int(col)] <= cut else right)
    if mode == "knn":
        d = np.sum(((m["x"] - x) / m["scale"]) ** 2, axis=1)
        idx = np.argsort(d, kind="stable")[:4]
        return int(((1 / np.maximum(d[idx], 1e-8)) @ m["cost"][idx]).argmin())
    if mode == "ann":
        z = (x - m["mean"]) / m["scale"]
        h = np.tanh(z @ m["w1"].T + m["b1"])
        h = np.tanh(h @ m["w2"].T + m["b2"])
        return int((z @ m["skip"].T + h @ m["w3"].T + m["b3"]).argmin())
    if mode == "forest":
        t = np.arange(len(m["leaf"]))
        ids = np.zeros(len(t), dtype=int)
        for _ in range(5):
            go_right = x[m["columns"][t, ids]] > m["cuts"][t, ids]
            ids = np.where(m["leaf"][t, ids], ids, 2 * ids + 1 + go_right)
        return int(m["values"][t, ids].mean(axis=0).argmin())
    raise ValueError(f"Unknown mode {mode}")


def mesh_validation(reports):
    held = []
    sizes = sorted({r["case"]["config"]["cells"] for r in reports})
    for size in sizes:
        fitrows = [x for r in reports if r["case"]["config"]["cells"] != size for x in r["roles"]]
        models = fit(fitrows)
        for r in reports:
            if r["case"]["config"]["cells"] != size:
                continue
            changes = dict.fromkeys(MODES + ("oracle",), 0.0)
            selected = {}
            for row in r["roles"]:
                x = np.asarray(row["features"])
                role = row["role"]
                choices = {"fixed": BASE, "oracle": int(np.argmin(row["cost_ratio"]))}
                choices.update({mode: pick(mode, x, weights[role]) for mode, weights in models.items()})
                selected[role] = {mode: THRESHOLDS[j] for mode, j in choices.items()}
                for mode, j in choices.items():
                    if str(j) in row["failures"] or j in row["failures"]:
                        changes[mode] = None
                    elif changes[mode] is not None:
                        changes[mode] += np.median(row["seconds"][j]) - np.median(row["seconds"][BASE])
            wall = np.median(r["baseline_seconds"])
            ratios = {mode: None if val is None else float(1 + val / wall) for mode, val in changes.items()}
            if any(v is not None and v <= 0 for v in ratios.values()):
                raise ValueError("Replay delta exceeded full baseline; training label timing is inconsistent")
            held.append(dict(case=r["case"], ratios=ratios, thresholds=selected))
    return held


def assess(cv):
    modes = MODES + ("oracle",)
    log_ratio = np.asarray(
        [[np.nan if r["ratios"][m] is None else np.log(r["ratios"][m]) for m in modes] for r in cv]
    )
    eligible = np.isfinite(log_ratio).all(axis=0)
    stats = {
        m: {
            "failures": int(np.sum(~np.isfinite(log_ratio[:, i]))),
            "reduction": float(1 - np.exp(np.mean(log_ratio[:, i]))) if eligible[i] else None,
        }
        for i, m in enumerate(modes)
    }
    controls = [i for i, m in enumerate(modes) if eligible[i] and m not in ("ann", "oracle")]
    best = min(controls, key=lambda k: np.mean(log_ratio[:, k]))

    def breakdown(key):
        result = {}
        groups = [key(row["case"]) for row in cv]
        for group in sorted(set(groups)):
            selected = log_ratio[np.array([g == group for g in groups])]
            result[str(group)] = {
                mode: (
                    float(1 - np.exp(np.mean(selected[:, i]))) if np.isfinite(selected[:, i]).all() else None
                )
                for i, mode in enumerate(modes)
            }
        return result

    info = dict(
        stats=stats,
        strongest=modes[best],
        run_test=False,
        increment_over_control=None,
        bootstrap_lower_5=None,
        by_size=breakdown(lambda case: case["config"]["cells"]),
        by_stratum=breakdown(lambda case: case["stratum"]),
    )
    ann = modes.index("ann")
    if eligible[ann]:
        increment = float(1 - np.exp(np.mean(log_ratio[:, ann] - log_ratio[:, best])))
        sizes = np.array([r["case"]["config"]["cells"] for r in cv])
        unique = sorted(set(sizes))
        groups = np.stack([np.flatnonzero(sizes == n) for n in unique])
        rng = np.random.default_rng(SEED + 117)
        grow = rng.integers(len(groups), size=(3000, len(groups), 1))
        within = rng.integers(groups.shape[1], size=(3000, *groups.shape))
        ids = groups[grow, within].reshape(3000, -1)
        boot = np.mean(log_ratio[ids], axis=1)
        lower = float(np.quantile(1 - np.exp(boot[:, ann] - boot[:, controls].min(axis=1)), 0.05))
        info.update(
            increment_over_control=increment,
            bootstrap_lower_5=lower,
            ann_reduction_vs_fixed_5_95=np.quantile(1 - np.exp(boot[:, ann]), [0.05, 0.95]).tolist(),
            run_test=bool(stats["ann"]["reduction"] >= 0.10 and increment >= 0.01 and lower > 0),
        )
    return info


def store_models(out, models):
    manifest = {}
    for mode, weights in models.items():
        path = out / f"{mode}.npz"
        tmp = out / f"staging-{mode}.npz"
        np.savez(tmp, **{role + "_" + k: v for role in ROLES for k, v in weights[role].items()})
        tmp.replace(path)
        manifest[mode] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(out / "frozen.json", manifest)


def load(out, mode):
    with np.load(out / f"{mode}.npz", allow_pickle=False) as data:
        return {
            role: {k.removeprefix(role + "_"): data[k] for k in data if k.startswith(role + "_")}
            for role in ROLES
        }


def policy(mode, out, simple):
    if mode == "fixed":
        return None

    def build(cfg, geom):
        w = simple[mode] if mode in simple else load(out, mode)

        def select(a, role, horizon):
            m = w[role]
            if mode == "constant":
                return THRESHOLDS[int(m["value"])]
            if mode == "rule":
                col, cut, left, right = m["rule"]
                # Deploy the trained scalar rule directly when it only needs cheap context.
                context = {
                    0: np.log2(a.shape[0]),
                    1: np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
                    2: np.log2(horizon),
                    3: float(role == "pressure"),
                    8: geom["p90_condition_bound"],
                    9: geom["minimum_singular_bound"],
                    10: geom["grading"],
                    11: geom["strength"],
                }
                if int(col) in context:
                    return THRESHOLDS[int(left if context[int(col)] <= cut else right)]
            return THRESHOLDS[pick(mode, features(a, cfg, role, horizon, geom), m)]

        return select

    return build


def evaluate(out, d):
    simple = {m: load(out, m) for m in ("rule", "constant")}
    summaries = []
    for idx, case in enumerate(d["test"]):
        stop_if_late(d)
        target = out / f"test-{idx:03}.json"
        if target.exists() and len(read(target)["rounds"]) == 6:
            rounds = read(target)["rounds"]
        else:
            for m in MODES:
                try:
                    run_case(case, policy(m, out, simple))
                except RuntimeError as exc:
                    if m == "fixed" or not str(exc).startswith("CG failed"):
                        raise
            rng = np.random.default_rng([SEED + 987, idx])
            perm = rng.permutation(MODES)
            pattern = np.array([0, 1, 5, 2, 4, 3])
            rounds = []
            for off in rng.permutation(6):
                stop_if_late(d)
                order = perm[(pattern + off) % 6].tolist()
                runs, fields = {}, {}
                for m in order:
                    try:
                        runs[m], fields[m], _ = run_case(case, policy(m, out, simple))
                    except RuntimeError as exc:
                        if m == "fixed" or not str(exc).startswith("CG failed"):
                            raise
                        runs[m] = {"failure": str(exc)}
                for m in fields:
                    diff = {
                        k: float(np.max(np.abs(fields[m][k] - fields["fixed"][k]))) for k in ("u", "v", "p")
                    }
                    if (
                        not np.isfinite(list(diff.values())).all()
                        or max(diff["u"], diff["v"]) > 1e-6
                        or diff["p"] > 1e-5
                    ):
                        runs[m]["failure"] = "Field mismatch"
                    runs[m]["field_difference"] = diff
                rounds.append(dict(order=order, runs=runs))
                save(target, dict(case=case, rounds=rounds))
        failures = {m: sum("failure" in r["runs"][m] for r in rounds) for m in MODES}
        med = {
            m: None if failures[m] else float(np.median([r["runs"][m]["seconds"] for r in rounds]))
            for m in MODES
        }
        summaries.append(dict(case=case, medians=med, failures=failures))
    gains = {
        m: (
            None
            if any(s["failures"][m] for s in summaries)
            else float(
                1 - np.exp(np.mean([np.log(s["medians"][m] / s["medians"]["fixed"]) for s in summaries]))
            )
        )
        for m in MODES
    }
    save(out / "held-out-summary.json", dict(reductions=gains, cases=summaries))


def finish(out, reports, d):
    stop_if_late(d)
    if (out / "cv.json").exists():
        result = read(out / "cv.json")["decision"]
    else:
        held = mesh_validation(reports)
        result = assess(held)
        save(out / "cv.json", dict(decision=result, cases=held))
    print("Training CV", result, flush=True)
    if not (out / "frozen.json").exists():
        store_models(out, fit([row for record in reports for row in record["roles"]]))
    for mode, h in read(out / "frozen.json").items():
        if hashlib.sha256((out / f"{mode}.npz").read_bytes()).hexdigest() != h:
            raise ValueError("Changed model artifact")
    if result["run_test"]:
        evaluate(out, d)

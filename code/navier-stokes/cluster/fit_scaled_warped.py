"""Fit the warped selector with mesh-held-out early stopping and a separate test."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from benchmark_selector import VelocitySelector
from benchmark_warped_thresholds import BASE, THRESHOLDS, save
from ns_amg.pipeline import new_directory
from scaled_warped import DEFAULT_SIZE, PRESETS, REPEATS, design


def load_data(path, backend, size):
    with np.load(path, allow_pickle=False) as data:
        specs = json.loads(str(data["design"]))
        environment = json.loads(str(data["environment"]))
        x, t, wall = data["features"], data["seconds"], data["baseline_seconds"]
    expected = list(design(backend, size))
    n = len(expected)
    if len(specs) != n:
        raise ValueError("Wrong number of cases")

    # NumPy uniform and exp round differently on x86 and ARM. Only the
    # three sampled continuous inputs may differ by floating-point noise.
    def sampled_values(row):
        case = row["case"]
        cfg = case["config"]
        return case.pop("strength"), cfg.pop("dt"), cfg.pop("viscosity")

    for spec, original in zip(specs, expected):
        a, b = sampled_values(spec), sampled_values(original)
        if spec != original or not np.allclose(a, b, atol=0, rtol=1e-14):
            raise ValueError("Unexpected case, split or backend")
    if (x.shape != (n, 2, 10) or not np.isfinite(x).all()
            or wall.shape != (n, 3) or not np.isfinite(wall).all() or (wall <= 0).any()
            or t.shape != (n, 2, len(THRESHOLDS), REPEATS)):
        raise ValueError("Invalid features or timing arrays")
    failed = np.isnan(t).all(axis=-1)
    if failed[:, :, BASE].any() or not np.isfinite(t[~failed]).all() or (t[~failed] <= 0).any():
        raise ValueError("Missing or invalid timing")
    median = np.median(t, axis=-1)
    ratio = np.where(failed, 100., median / median[:, :, BASE, None])
    splits = np.array([s["split"] for s in specs])
    return x, ratio, median, np.median(wall, axis=1), splits, environment


def train_model(x, ratio, splits, hidden, path, seed=7):
    torch.manual_seed(seed)
    train, val = splits == "train", splits == "validation"
    mean = x[train].mean(axis=(0, 1))
    scale = np.maximum(x[train].std(axis=(0, 1)), 1e-6)

    def tensors(mask):
        inputs = ((x[mask] - mean) / scale).reshape(-1, 10)
        targets = np.log(ratio[mask]).astype(np.float32).reshape(-1, len(THRESHOLDS))
        return torch.from_numpy(inputs), torch.from_numpy(targets)

    inputs, targets = tensors(train)
    vx, vy = tensors(val)
    model = nn.Sequential(nn.Linear(10, hidden), nn.Tanh(), nn.Linear(hidden, len(THRESHOLDS)))
    lr = .001 * (294 / hidden)**.5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()
    history = []
    best_loss, best_epoch = np.inf, 0
    for epoch in range(1, 101):
        for batch in torch.randperm(len(inputs)).split(256):
            optimizer.zero_grad()
            loss = criterion(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation = criterion(model(vx), vy).item()
            history.append({"train": criterion(model(inputs), targets).item(), "validation": validation})
        if not np.isfinite(validation):
            raise ValueError("Nonfinite validation loss")
        if validation < best_loss:
            best_loss, best_epoch, best = validation, epoch, deepcopy(model.state_dict())
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best)
    w1, b1, w2, b2 = [p.detach().numpy() for p in model.parameters()]
    np.savez(path, w1=w1, b1=b1, w2=w2, b2=b2, mean=mean, scale=scale)
    selector = VelocitySelector(path)
    with torch.no_grad():
        np.testing.assert_allclose(selector.scores(x[val].reshape(-1, 10)),
                                   model(vx).numpy(), atol=1e-5)
    return {"parameters": sum(p.numel() for p in model.parameters()), "hidden": hidden,
            "seed": seed, "learning_rate": lr, "best_epoch": best_epoch, "loss": history}


def score(picks, times, wall):
    chosen = np.take_along_axis(times, picks[..., None], axis=-1)[..., 0]
    ratios = 1 + (chosen - times[:, :, BASE]).sum(axis=1) / wall
    invalid = ~np.isfinite(ratios) | (ratios <= 0)
    return {"invalid_cases": int(invalid.sum()),
            "projected_gain_vs_fixed": None if invalid.any() else float(1 - np.exp(np.mean(np.log(ratios))))}


def fit(source, output, backend, size):
    torch.set_num_threads(1)
    x, ratio, times, wall, splits, environment = load_data(source, backend, size)
    out = new_directory(output)
    test = splits == "test"
    report = {"backend": backend, "environment": environment, "torch": str(torch.__version__),
              "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "cases": {s: int((splits == s).sum()) for s in ("train", "validation", "test")},
              "metric": "Test geometric mean time reduction vs warm 0.5 from replays, excluding inference"}
    constant = ratio[splits == "train"].mean(axis=0).argmin(axis=1)
    report["constant"] = score(np.tile(constant, (int(test.sum()), 1)), times[test], wall[test])
    report["constant"]["thresholds"] = np.asarray(THRESHOLDS)[constant].tolist()
    for name, hidden in (("baseline", 8), ("model", PRESETS[size][1])):
        path = out / (name + ".npz")
        report[name] = train_model(x, ratio, splits, hidden, path)
        scores = VelocitySelector(path).scores(x[test])
        report[name].update(score(scores.argmin(axis=-1), times[test], wall[test]))
        report[name]["test_log_mae"] = float(np.abs(scores - np.log(ratio[test])).mean())
    save(out / "training.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("pyamg", "petsc-cuda"), default="pyamg")
    parser.add_argument("--size", choices=PRESETS, default=DEFAULT_SIZE)
    args = parser.parse_args()
    result = fit(args.source, args.output, args.backend, args.size)
    print(result["cases"], result["model"]["parameters"], result["model"]["projected_gain_vs_fixed"])

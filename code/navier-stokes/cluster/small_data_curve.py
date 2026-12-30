"""Measure how much training data the 142-parameter warped selector uses."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from benchmark_selector import VelocitySelector
from benchmark_warped_thresholds import THRESHOLDS, save
from fit_scaled_warped import load_data, score, train_model
from ns_amg.pipeline import new_directory

SIZES = (100, 500, 1000, 2500, 5000)
SEEDS = tuple(range(7, 27))


def training_indices(cells, seed=None):
    """Interleave equal numbers per mesh, preserving both roles in every case."""
    meshes = np.unique(cells)
    groups = [np.flatnonzero(cells == m) for m in meshes]
    if seed is not None:
        rng = np.random.default_rng([32893, seed])
        groups = [rng.permutation(group) for group in groups]
    return np.stack(groups, axis=1).ravel()


def compare(a, b):
    delta = (np.array(a) - np.array(b)) * 100
    return {"mean_difference_pp": float(delta.mean()), "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum())}


def curve(source, destination):
    torch.set_num_threads(1)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    archive = json.loads(source.with_name("training.json").read_text())
    if checksum != archive["data_sha256"]:
        raise ValueError("Training data checksum mismatch")
    x, ratio, t, wall, split, env = load_data(source, "petsc-cuda", "50k")
    train, val, test = [np.flatnonzero(split == s) for s in ("train", "validation", "test")]
    with np.load(source, allow_pickle=False) as data:
        cells = np.array([s["case"]["config"]["cells"] for s in json.loads(str(data["design"]))])
    if len(train) != SIZES[-1] or len(val) != 100 or len(test) != 100:
        raise ValueError("Expected the complete 5,200-case L4 dataset")
    out = new_directory(destination)
    result = {"sha256": checksum, "environment": env, "torch": str(torch.__version__),
              "parameters": 142, "seeds": SEEDS, "validation_cases": len(val), "test_cases": len(test),
              "metric": "Projected gain vs warm 0.5 on the same held-out cases, excluding inference."}

    def gain(picks, ids=test):
        value = score(picks, t[ids], wall[ids])["projected_gain_vs_fixed"]
        if value is None:
            raise ValueError("Unusable held-out timing")
        return value

    def trial(indices, seed, path):
        # The optimizer sees only the selected training groups and validation set.
        ids = np.concatenate((indices, val))
        meta = train_model(x[ids], ratio[ids], split[ids], 8, path, seed)
        if meta["parameters"] != 142:
            raise ValueError("Unexpected width")
        scores = VelocitySelector(path).scores(x[test])
        picks = scores.argmin(axis=-1)
        const = ratio[indices].mean(axis=0).argmin(axis=1)
        return {"seed": seed, "best_epoch": meta["best_epoch"], "gain": gain(picks),
                "constant": np.asarray(THRESHOLDS)[const].tolist(),
                "constant_gain": gain(np.tile(const, (len(test), 1))),
                "log_mae": float(abs(scores - np.log(ratio[test])).mean()),
                "by_mesh": {str(n): gain(picks[cells[test] == n], test[cells[test] == n])
                            for n in np.unique(cells[test])}}

    with TemporaryDirectory() as work:
        for mode in ("prefix", "resampled"):
            fits = {}
            for size in SIZES:
                rows = []
                for seed in SEEDS:
                    if mode == "resampled" and size == len(train):
                        # Same full training set and order for the paired comparison.
                        rows = result["prefix"][str(size)]["runs"]
                        break
                    order = training_indices(cells[train], seed if mode == "resampled" else None)
                    selected = train[order[:size]]
                    path = out / "model.npz" if size == len(train) and seed == SEEDS[0] else Path(work) / "tmp.npz"
                    rows.append(trial(selected, seed, path))
                gains = [r["gain"] for r in rows]
                controls = [r["constant_gain"] for r in rows]
                fits[str(size)] = {"gain_mean": float(np.mean(gains)), "gain_sd": float(np.std(gains, ddof=1)),
                                   "constant_mean": float(np.mean(controls)),
                                   "mae_mean": float(np.mean([r["log_mae"] for r in rows])),
                                   "vs_constant": compare(gains, controls), "runs": rows}
                print(mode, size, {k: v for k,v in fits[str(size)].items() if k != "runs"}, flush=True)
            result[mode] = fits
            result[mode + "_5000_vs_500"] = compare(*[[row["gain"] for row in fits[n]["runs"]]
                                                      for n in ("5000", "500")])
            save(out / "curve.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    curve(args.source, args.destination)

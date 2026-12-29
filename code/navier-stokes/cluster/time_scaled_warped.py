"""Measure full held-out simulations with model loading, selection and field checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_warped_thresholds import ROLES, THRESHOLDS, paired_round, save
from scaled_warped import DEFAULT_SIZE, PRESETS, design


def benchmark(folder, destination, size):
    if destination.exists():
        raise FileExistsError(destination)
    report = json.loads((folder / "training.json").read_text())
    if report["backend"] != "pyamg":
        raise ValueError("This workstation comparison requires PyAMG labels")
    if report["model"]["hidden"] != PRESETS[size][1]:
        raise ValueError("Wrong selector width for this branch")
    controls = {r: {"constant": THRESHOLDS.index(t)}
                for r, t in zip(ROLES, report["constant"]["thresholds"])}
    modes = ["fixed", "constant", "ann"]
    rng = np.random.default_rng(945)
    rows = []
    for spec in design("pyamg", size):
        if spec["split"] != "test":
            continue
        case = spec["case"]
        paired_round(case, modes, folder, controls, "pyamg")
        # Give each method one turn in each position after warm-up.
        order = rng.permutation(modes)
        rounds = [paired_round(case, np.roll(order, i).tolist(), folder, controls, "pyamg")
                  for i in range(len(modes))]
        times = {m: [r["runs"][m]["seconds"] for r in rounds] for m in modes}
        rows.append({"test_index": spec["index"], "seconds": times,
                     "thresholds": {role: rounds[0]["runs"]["ann"]["linear"][role]["theta"]
                                    for role in ROLES}})
    med = {m: np.array([np.median(r["seconds"][m]) for r in rows]) for m in modes}
    gains = {m: float(1 - np.exp(np.log(med[m] / med["fixed"]).mean())) for m in modes}
    save(destination, {"gain_vs_fixed": gains, "cases": rows})
    return gains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(benchmark(args.folder, args.destination, DEFAULT_SIZE))

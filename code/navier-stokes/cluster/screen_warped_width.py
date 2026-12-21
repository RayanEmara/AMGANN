"""Compare hidden widths on the archived warped GPU training cases, holding out each mesh size."""
import argparse
from pathlib import Path

import numpy as np

from benchmark_selector import train
from benchmark_warped_gpu import check_record, digest, protocol, read_checkpoint
from benchmark_warped_thresholds import save, training_mesh_validation
from ns_amg.pipeline import new_directory


def run(source, output, hidden=128, seeds=range(7, 17)):
    if hidden <= 8:
        raise ValueError("Choose a width larger than the original 8 units")
    design = protocol("cluster")
    records = []
    for i, case in enumerate(design["train"]):
        expected = {"kind": "label", "design": digest(design), "case": case}
        record = read_checkpoint(source / f"label-{i:03}.json", expected)["record"]
        check_record(record, case, design)
        records.append(record)
    rows = [row for record in records for row in record["roles"]]
    out = new_directory(output)
    summary = {
        "cases": len(records), "operators": len(rows), "labels_sha256": digest(rows),
        "metric": "Projected geometric mean time reduction vs warm 0.5 from leave-one-size-out replays, excluding inference.",
        "seeds": list(seeds), "export_seed": seeds[0], "models": {},
    }
    for width in (8, hidden):
        folder = new_directory(out / f"width-{width}")
        gains = []
        for seed in seeds:
            cv = training_mesh_validation(records, hidden=width, seed=seed)
            save(folder / f"validation-{seed}.json", cv)
            gains.append(cv["aggregate"]["ann"]["case_weighted_estimated_gain"])
        summary["constant_gain"] = cv["aggregate"]["constant"]["case_weighted_estimated_gain"]
        path = train(rows, folder, "model.npz", hidden=width, seed=seeds[0])
        with np.load(path, allow_pickle=False) as weights:
            count = sum(weights[key].size for key in ("w1", "b1", "w2", "b2"))
        summary["models"][width] = {
            "parameters": count, "gains": gains,
            "mean_gain": None if None in gains else float(np.mean(gains)),
        }
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hidden", type=int, default=128)
    args = parser.parse_args()
    print(run(args.source, args.output, args.hidden))

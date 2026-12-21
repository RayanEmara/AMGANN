"""Compare cold and extrapolated CG starts, with fixed or learned AMG thresholds."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.network import Predictor
from ns_amg.pipeline import new_directory, write_json


def benchmark(cells, model, output):
    modes = ("fixed_cold", "ann_cold", "fixed_warm", "ann_warm")
    def run(mode):
        policy, start_type = mode.split("_")
        config = Config(cells=cells, dt=0.0003, viscosity=0.05, steps=24, warm_start=start_type == "warm")
        start = perf_counter()
        selector = Predictor(model, "petsc-cuda") if policy == "ann" else None
        report, fields, _ = simulate(config, "petsc-cuda", selector)
        return {"seconds": perf_counter() - start, "report": report}, fields

    for mode in modes:
        run(mode)
    rounds = []
    # Each method occupies each timing position once, with balanced predecessors.
    for offset in range(4):
        order = [modes[(i + offset) % 4] for i in (0, 1, 3, 2)]
        runs, fields = {}, {}
        for mode in order:
            runs[mode], fields[mode] = run(mode)
        for mode in order:
            diffs = {k: float(np.max(np.abs(fields[mode][k] - fields["fixed_cold"][k]))) for k in ("u", "v", "p")}
            if max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
                raise RuntimeError(f"Field mismatch on mesh {cells}: {mode} {diffs}")
            runs[mode]["differences"] = diffs
        rounds.append({"order": order, "runs": runs})
        write_json(output / f"comparison-{cells}.json", rounds)
        print(cells, len(rounds), {m: runs[m]["seconds"] for m in modes}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = new_directory(args.output)
    for cells in (96, 112):
        benchmark(cells, args.model, output)

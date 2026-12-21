"""Compare learned and conventional small pressure deflation spaces on CPU."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_pressure_space import compare
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.pressure_recycling import PressureRecycling
from ns_amg.pressure_ritz import RitzPressure, train


def cases(sizes, viscosities, waves):
    return [Config(cells=n, viscosity=nu, dt=.0001, warm_start=True, steps=24, x_waves=wx)
            for n in sizes for nu in viscosities for wx in waves]


def main(args):
    out = new_directory(args.output)
    fit_cases = cases((25, 36, 49, 62), (.02, .18), (1, 2))
    tests = cases((55, 78), (.055,), (1, 3))
    modes = ["linear", "fischer", "lowest", "ridge", "ann"]
    design = {"training": [asdict(c) for c in fit_cases], "tests": [asdict(c) for c in tests],
              "modes": modes, "rank": 4, "rounds": args.rounds, "backend": "pyamg", "seed": 968}
    write_json(out / "design.json", design)
    start = perf_counter()
    groups = []
    labels = []
    for c in fit_cases:
        p = RitzPressure("collect")
        try:
            simulate(c, "pyamg", structured=True, guess_policy=p, preconditioner_factory=p.bind)
            x, y = p.training_labels()
        finally:
            p.close()
        groups.append((x, y))
        labels.append({"config": asdict(c), "features": x.tolist(), "iteration_saving": y.tolist()})
    write_json(out / "training-labels.json", labels)
    model = out / "pressure-ritz.npz"
    train(groups, model)
    design.update(offline_seconds=perf_counter() - start, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    write_json(out / "design.json", design)
    rng = np.random.default_rng(design["seed"])

    def run(c, mode):
        start = perf_counter()
        policy = None
        if mode == "fischer":
            policy = PressureRecycling("fischer")
        elif mode != "linear":
            policy = RitzPressure(mode, model_path=model)
        try:
            report, fields, _ = simulate(c, "pyamg", structured=True, guess_policy=policy,
                                         preconditioner_factory=policy.bind if policy else None)
        finally:
            if policy:
                policy.close()
        return {"seconds": perf_counter() - start, "linear": report["linear"],
                "diagnostics": report["diagnostics"], "ritz_indices": getattr(policy, "selected", [])}, {
                    k: fields[k] for k in ("u", "v", "p")}

    for c in tests:
        for m in modes:
            run(c, m)
        rows = []
        order = rng.permutation(modes)
        for rep in range(args.rounds):
            values, fields = {}, {}
            sequence = np.roll(order, rep).tolist()
            for m in sequence:
                values[m], fields[m] = run(c, m)
            compare(values, fields)
            rows.append({"order": sequence, "runs": values})
            write_json(out / f"case-{c.cells}-wave{c.x_waves}.json", rows)
        print(c.cells, c.x_waves, {m: (values[m]["linear"]["pressure"]["iterations"],
                                    round(np.median([r["runs"][m]["seconds"] for r in rows]), 4))
                                   for m in modes}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    main(parser.parse_args())

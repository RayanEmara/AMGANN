"""Screen the added pressure information from past inner PCG iterations on CPU."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_pressure_space import compare
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.pressure_recycling import PressureRecycling


def run(case, mode):
    start = perf_counter()
    policy = None if mode == "linear" else PressureRecycling(mode)
    try:
        report, fields, _ = simulate(case, "pyamg", structured=True, guess_policy=policy,
                                     preconditioner_factory=policy.bind if policy else None)
    finally:
        if policy:
            policy.close()
    seconds = perf_counter() - start
    check = {}
    if policy and policy.rank:
        q, z = policy.q[:, :policy.rank], policy.z[:, :policy.rank]
        check = {"orthogonality": float(np.linalg.norm(q.T @ q - np.eye(policy.rank), ord=2)),
                 "image_drift": float(np.linalg.norm(policy.matrix @ z - q, axis=0).max())}
        if not np.isfinite(list(check.values())).all() or max(check.values()) > 1e-7:
            raise RuntimeError(f"Invalid recycling pairs: {check}")
    return {"seconds": seconds, "linear": report["linear"], "basis_checks": check,
            "diagnostics": report["diagnostics"], "history": policy.steps if policy else []}, {
                k: fields[k] for k in ("u", "v", "p")}


def main(args):
    out = new_directory(args.output)
    cases = [Config(cells=n, dt=0.0001, viscosity=.05, warm_start=True, steps=24, x_waves=wx)
             for n in args.meshes for wx in (1, 3)]
    modes = tuple(args.modes)
    if "linear" not in modes or len(set(modes)) != len(modes):
        raise ValueError("The accuracy control requires unique modes including linear")
    write_json(out / "design.json", {"cases": [asdict(c) for c in cases], "modes": modes,
               "rounds": args.rounds, "backend": "pyamg", "seed": 194})
    rng = np.random.default_rng(194)
    for c in cases:
        for mode in modes:
            run(c, mode)
        records = []
        order = rng.permutation(modes)
        for i in range(args.rounds):
            runs, fields = {}, {}
            sequence = np.roll(order, i).tolist()
            for m in sequence:
                runs[m], fields[m] = run(c, m)
            compare(runs, fields)
            records.append({"order": sequence, "runs": runs})
            write_json(out / f"case-{c.cells}-wave{c.x_waves}.json", records)
        print(c.cells, c.x_waves,
              {m: (runs[m]["linear"]["pressure"]["iterations"],
                   runs[m]["history"][-1]["rank"] if runs[m]["history"] else 0,
                   round(np.median([r["runs"][m]["seconds"] for r in records]), 4)) for m in modes},
              flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", choices=("linear", "fischer", "krylov",
                   "fischer_deflated", "krylov_deflated"), default=("linear", "fischer", "krylov"))
    p.add_argument("--meshes", type=int, nargs="+", default=(54, 73))
    p.add_argument("--rounds", type=int, default=3)
    main(p.parse_args())

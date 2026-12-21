"""Compare trained and analytic velocity polynomial warm starts on unseen meshes."""
import argparse
import json
import hashlib
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.velocity_polynomial import MODES, VelocityPolynomial, fit
from ns_amg.device_polynomial import DevicePolynomial

DEVICE_MODES = ("device_ann", "device_table", "device_chebyshev", "device_least_squares")


def cfg(n, nu, steps, dt):
    return Config(cells=n, viscosity=nu, steps=steps, dt=dt, warm_start=True)


def main(args):
    out, modes, rounds = args.output, args.modes, args.rounds
    backend, seed, model = args.backend or "pyamg", args.seed, args.model
    training = [cfg(n, nu, args.steps, args.dt) for n in args.train_meshes for nu in (0.015, 0.1, 0.5)]
    tests = [replace(cfg(n, nu, args.steps, args.dt), x_waves=x, y_waves=y)
             for n in args.test_meshes for nu in args.test_viscosities
             for x, y in (args.test_wave or [(1, 1)])]
    if args.confirm_from:
        source = json.loads((args.confirm_from / "design.json").read_text())
        model = args.confirm_from / "polynomial.npz"
        tests = [Config(**c) for c in source["tests"]]
        backend, modes, rounds = args.backend or source["backend"], source["modes"], source["rounds"]
        seed = args.seed if args.seed is not None else source.get("seed", 451) + 1
    if model is not None:
        source = json.loads((model.parent / "design.json").read_text())
        training = [Config(**c) for c in source["training"]]
        if "model_sha256" in source and hashlib.sha256(model.read_bytes()).hexdigest() != source["model_sha256"]:
            raise ValueError("Frozen model differs from the source design")
    if {c.cells for c in training} & {c.cells for c in tests}:
        raise ValueError("Training and test mesh sizes must be disjoint")
    if "baseline" not in modes or len(set(modes)) != len(modes) or rounds < 1:
        raise ValueError("Select positive rounds and distinct modes including baseline")
    if backend == "pyamg" and set(modes).intersection(DEVICE_MODES):
        raise ValueError("Native vector corrections require a PETSc backend")
    new_directory(out)
    path = out / "polynomial.npz"
    seed = 451 if seed is None else seed
    design = {"training": [asdict(c) for c in training], "tests": [asdict(c) for c in tests],
              "modes": modes, "rounds": rounds, "backend": backend, "seed": seed}
    write_json(out / "design.json", design)
    if model is None:
        start = perf_counter()
        examples = []
        for case in training:
            policy = VelocityPolynomial("collect")
            simulate(case, backend, structured=True, guess_policy=policy, preconditioner_factory=policy.bind)
            examples.extend(policy.examples)
        fit(examples, path)
        write_json(out / "training.json", {"seconds": perf_counter() - start, "examples": len(examples)})
    else:
        shutil.copyfile(model, path)
    design["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / "design.json", design)
    def build(mode):
        if mode in DEVICE_MODES:
            return DevicePolynomial(mode.removeprefix("device_"), path)
        return VelocityPolynomial(mode, path)
    evaluate(out, backend, tests, modes, seed, rounds, build)


def evaluate(out, backend, tests, modes, seed, rounds, build_policy):
    rng = np.random.default_rng(seed)

    def measure(case, mode):
        start = perf_counter()
        if mode == "baseline":
            report, fields, _ = simulate(case, backend, structured=True)
        else:
            policy = build_policy(mode)
            try:
                report, fields, _ = simulate(case, backend, structured=True, guess_policy=policy,
                                             preconditioner_factory=policy.bind)
            finally:
                close = getattr(policy, "close", None)
                if close is not None:
                    close()
        return {"seconds": perf_counter() - start, "linear": report["linear"],
                "selection_seconds": report["selection_seconds"]}, fields

    for case in tests:
        for mode in modes:
            measure(case, mode)
        records = []
        order = list(rng.permutation(modes))
        for rep in range(rounds):
            if rep % len(modes) == 0:
                order = list(rng.permutation(modes))
            runs, fields = {}, {}
            sequence = order[rep % len(modes):] + order[:rep % len(modes)]
            for mode in sequence:
                runs[mode], fields[mode] = measure(case, mode)
            for mode in modes:
                diffs = [float(np.max(np.abs(fields[mode][k] - fields["baseline"][k]))) for k in ("u", "v", "p")]
                if not np.isfinite(diffs).all() or max(diffs[:2]) > 1e-6 or diffs[2] > 1e-5:
                    raise RuntimeError(f"{mode} field mismatch: {diffs}")
                runs[mode]["field_differences"] = diffs
            records.append({"order": sequence, "runs": runs})
            name = f"case-{case.cells}-{case.viscosity:g}"
            if (case.x_waves, case.y_waves) != (1, 1):
                name += f"-waves{case.x_waves}x{case.y_waves}"
            write_json(out / (name + ".json"), records)
        print(case.cells, case.viscosity, (case.x_waves, case.y_waves), {k: round(np.median([r["runs"][k]["seconds"] for r in records]), 4)
                                           for k in modes}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("pyamg", "petsc", "petsc-cuda"))
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--dt", type=float, default=0.00018)
    p.add_argument("--seed", type=int)
    p.add_argument("--test-viscosities", type=float, nargs="+", default=[0.035, 0.25])
    p.add_argument("--test-wave", type=int, nargs=2, action="append", metavar=("X", "Y"))
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--train-meshes", nargs="+", type=int, default=[20, 32, 48, 72])
    p.add_argument("--test-meshes", nargs="+", type=int, default=[44, 68])
    p.add_argument("--modes", nargs="+", choices=MODES + DEVICE_MODES, default=list(MODES))
    source = p.add_mutually_exclusive_group()
    source.add_argument("--confirm-from", type=Path, help="Repeat all source tests and arms with frozen weights")
    source.add_argument("--model", type=Path, help="Use a frozen model with its adjacent training design.json")
    main(p.parse_args())

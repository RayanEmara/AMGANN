"""Compare class-specific velocity corrections across held-out meshes and flows."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from benchmark_velocity_polynomial import evaluate
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.velocity_classes import ClassVelocityPolynomial
from ns_amg.velocity_polynomial import VelocityPolynomial, fit


MODES = ["baseline", "sampled", "class_sampled", "class_table", "class_ann"]


def cases(meshes, viscosities, waves, dt):
    return [Config(cells=n, viscosity=nu, x_waves=i, y_waves=j, dt=dt, steps=24, warm_start=True)
            for n in meshes for nu in viscosities for i, j in waves]


def main(args):
    out = new_directory(args.output)
    training = cases(args.train_meshes, (0.015, 0.1, 0.5), ((1, 1), (2, 2)), args.dt)
    tests = cases(args.test_meshes, (0.035, 0.25), ((1, 1), (2, 1), (1, 2)), args.dt)
    backend, rounds, seed, modes = args.backend or "pyamg", args.rounds, args.seed, MODES
    source = args.confirm_from or args.model_from
    if source:
        design = json.loads((source / "design.json").read_text())
        training = [Config(**c) for c in design["training"]]
        if args.confirm_from:
            tests = [Config(**c) for c in design["tests"]]
            modes, rounds = design["modes"], design["rounds"]
            backend = args.backend or design["backend"]
            seed = args.seed if args.seed is not None else design["seed"] + 1
    if {c.cells for c in training} & {c.cells for c in tests}:
        raise ValueError("Training and test meshes must be disjoint")
    seed = 593 if seed is None else seed
    path = out / "class-polynomial.npz"
    run_design = {"training": [asdict(c) for c in training], "tests": [asdict(c) for c in tests],
                  "backend": backend, "rounds": rounds, "seed": seed, "modes": modes}
    write_json(out / "design.json", run_design)
    if source:
        frozen = source / path.name
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != design["model_sha256"]:
            raise ValueError("Frozen weights differ from source design")
        shutil.copyfile(frozen, path)
    else:
        start = perf_counter()
        examples = []
        for case in training:
            policy = ClassVelocityPolynomial("collect")
            simulate(case, backend, structured=True, guess_policy=policy, preconditioner_factory=policy.bind)
            examples.extend(policy.examples)
        fit(examples, path)
        write_json(out / "training.json", {"seconds": perf_counter() - start, "examples": len(examples)})
    run_design["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / "design.json", run_design)

    def build(mode):
        if mode.startswith("class_"):
            return ClassVelocityPolynomial(mode.removeprefix("class_"), path)
        return VelocityPolynomial(mode)

    evaluate(out, backend, tests, modes, seed, rounds, build)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("pyamg", "petsc", "petsc-cuda"))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int)
    p.add_argument("--dt", type=float, default=0.00012)
    p.add_argument("--train-meshes", nargs="+", type=int, default=[20, 36, 64, 88])
    p.add_argument("--test-meshes", nargs="+", type=int, default=[58, 86])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--confirm-from", type=Path, help="Freeze model and repeat source test design")
    group.add_argument("--model-from", type=Path, help="Freeze model and evaluate a new test design")
    main(p.parse_args())

"""Freeze an error-trained velocity model and evaluate all unseen cases and controls."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from benchmark_velocity_classes import cases
from benchmark_velocity_polynomial import evaluate
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.residual_conditioned import ResidualConditioned, fit
from ns_amg.velocity_classes import ClassVelocityPolynomial
from ns_amg.velocity_polynomial import VelocityPolynomial


MODES = ["baseline", "sampled", "class_sampled", "error_ridge", "error_ann"]


def main(args):
    out = new_directory(args.output)
    training = cases(args.train_meshes, (0.01, 0.055, 0.22, 0.6), ((1, 1), (2, 1), (1, 2)), args.dt)
    tests = cases(args.test_meshes, (0.027, 0.17), ((1, 1), (3, 1)), args.dt)
    backend, rounds, seed, modes = args.backend or "pyamg", args.rounds, args.seed, MODES
    source = args.confirm_from or args.model_from
    if source:
        design = json.loads((source / "design.json").read_text())
        training = [Config(**c) for c in design["training"]]
        if args.confirm_from:
            tests = [Config(**c) for c in design["tests"]]
            modes, rounds, backend = design["modes"], design["rounds"], args.backend or design["backend"]
            seed = args.seed if args.seed is not None else design["seed"] + 1
    if {c.cells for c in training} & {c.cells for c in tests} or rounds < 1:
        raise ValueError("Require disjoint mesh sizes and positive timed rounds")
    path = out / "velocity-error.npz"
    seed = 634 if seed is None else seed
    record = {"training": [asdict(c) for c in training], "tests": [asdict(c) for c in tests],
              "backend": backend, "rounds": rounds, "seed": seed, "modes": modes}
    write_json(out / "design.json", record)
    if source:
        frozen = source / path.name
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != design["model_sha256"]:
            raise ValueError("Source weights failed checksum verification")
        shutil.copyfile(frozen, path)
    else:
        start = perf_counter()
        examples = []
        for i, c in enumerate(training):
            policy = ResidualConditioned("collect" if i % 2 == 0 else "collect_chebyshev")
            simulate(c, backend, structured=True, guess_policy=policy, preconditioner_factory=policy.bind)
            examples.extend(policy.examples)
        fit(examples, path)
        write_json(out / "training.json", {"seconds": perf_counter() - start, "examples": len(examples)})
    record["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / "design.json", record)

    def build(mode):
        if mode == "sampled":
            return VelocityPolynomial(mode)
        if mode == "class_sampled":
            return ClassVelocityPolynomial("sampled")
        return ResidualConditioned(mode, path)

    evaluate(out, backend, tests, modes, seed, rounds, build)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("pyamg", "petsc", "petsc-cuda"))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int)
    p.add_argument("--dt", type=float, default=0.00012)
    p.add_argument("--train-meshes", nargs="+", type=int, default=[22, 38, 66, 92])
    p.add_argument("--test-meshes", nargs="+", type=int, default=[62, 90])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--confirm-from", type=Path)
    group.add_argument("--model-from", type=Path)
    main(p.parse_args())

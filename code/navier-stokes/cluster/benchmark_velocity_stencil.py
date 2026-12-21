"""Frozen CPU comparison of geometry-conditioned Q2 sparse inverse correctors."""
import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from benchmark_velocity_polynomial import evaluate
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.velocity_polynomial import VelocityPolynomial
from ns_amg.velocity_stencil import RIDGE, VelocityStencil, fit_model


def config(cells, viscosity, waves):
    return Config(cells=cells, viscosity=viscosity, dt=.00012, steps=18, warm_start=True,
                  x_waves=waves[0], y_waves=waves[1])


def main(output):
    out = new_directory(output)
    training = [config(n, nu, wave) for n in (20, 36, 64) for nu in (.02, .10, .35)
                for wave in ((1, 1), (2, 1))]
    tests = [config(46, .055, (1, 2)), config(76, .18, (3, 1))]
    modes = ["baseline", "sampled", "patch", "table", "ann"]
    rounds, seed = 5, 923
    design = {"training": [asdict(c) for c in training], "tests": [asdict(c) for c in tests],
              "modes": modes, "rounds": rounds, "seed": seed, "ridge": RIDGE, "backend": "pyamg",
              "structured": True, "theta": 0.5, "stencil": "reflection-symmetric 5x5",
              "criterion": "ANN must beat the fixed patch, interpolated coefficients, sampled polynomial and warm baseline on both held-out cases by median total wall time."}
    write_json(out / "design.json", design)
    path = out / "stencil.npz"
    start = perf_counter()
    examples = []
    for c in training:
        policy = VelocityStencil("collect")
        simulate(c, "pyamg", structured=True, guess_policy=policy, preconditioner_factory=policy.bind)
        examples.extend(policy.examples)
    fit_model(examples, path)
    write_json(out / "training.json", {"seconds": perf_counter() - start, "examples": len(examples),
                                        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def build(mode):
        return VelocityPolynomial("sampled") if mode == "sampled" else VelocityStencil(mode, path)

    evaluate(out, "pyamg", tests, modes, seed, rounds, build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)

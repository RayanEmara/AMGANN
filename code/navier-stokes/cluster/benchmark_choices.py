"""GPU follow-up to the 96-cell experiment. Run with the same PETSc container."""
import argparse
import json
from pathlib import Path

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.linear import AMGSolver, SolverChoice
from ns_amg.pipeline import CANDIDATES, new_directory


def save(output, name, data):
    (output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def paired_comparison(config, output, repeats):
    def run(pc):
        selector = None if pc == "hypre" else lambda matrix, role, horizon: (
            SolverChoice("jacobi") if role == "velocity" else 0.5)
        return simulate(config, "petsc-cuda", selector)

    # Fresh warm-up for both policies. Alternate order to reduce drift.
    for pc in ("hypre", "jacobi"):
        run(pc)
    rows = []
    for repeat in range(repeats):
        fields = {}
        timings = {}
        for pc in (("hypre", "jacobi") if repeat % 2 == 0 else ("jacobi", "hypre")):
            result, fields[pc], _ = run(pc)
            timings[pc] = result
        differences = {k: float(np.max(np.abs(fields["hypre"][k] - fields["jacobi"][k])))
                       for k in ("u", "v", "p")}
        if max(differences["u"], differences["v"]) > 1e-6 or differences["p"] > 1e-5:
            raise RuntimeError(f"Field mismatch: {differences}")
        rows.append({"runs": timings, "max_difference": differences})
        save(output, f"paired-{config.cells}.json", rows)
        print(config.cells, repeat + 1, {k: r["wall_seconds"] for k, r in timings.items()}, flush=True)


def sweep(config, output):
    _, _, (matrices, rhs_sets) = simulate(config, "petsc-cuda", capture=True)
    rng = np.random.default_rng(34)
    trials = []
    for role, matrix in matrices.items():
        # Replay the same baseline right-hand sides for every threshold.
        def measure(theta):
            solver = AMGSolver(matrix, theta, "petsc-cuda", config.rtol)
            try:
                for rhs in rhs_sets[role]:
                    solver.solve(rhs)
                return solver.summary()
            finally:
                solver.close()
        measure(0.5)
        for repeat in range(3):
            for theta in rng.permutation(CANDIDATES):
                trials.append({"role": role, "repeat": repeat, **measure(float(theta))})
                save(output, "threshold-sweep.json", trials)
            print("sweep", role, repeat + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = new_directory(args.output)
    for n in (88, 96):
        case = Config(cells=n, dt=0.0003, viscosity=0.05, steps=24)
        paired_comparison(case, output, repeats=5)
    sweep(case, output)

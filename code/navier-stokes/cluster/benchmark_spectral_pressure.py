"""Freeze a learned spectral pressure policy, then screen PCG on numerical loads."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, Discretization, simulate
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, write_json
from ns_amg.spectral_pressure import fit_model, pressure_inverse

SIZES = (12, 20, 30, 44)
GRADES = (0., .75, 1.25, 2.)
MODES = ('amg', 'analytic', 'table', 'ann', 'schur-diagonal', 'exact-tensor')


def run(d, seq, mode, model):
    start = perf_counter()
    pc = None if mode == 'amg' else pressure_inverse(d, mode, model)
    solver = AMGSolver(d.pressure_matrix, .5, 'pyamg', d.config.rtol, preconditioning_matrix=pc)
    setup = perf_counter()-start
    old, latest = None, None
    solved = []
    try:
        for rhs in seq:
            guess = latest if old is None else 2*latest-old
            sol = solver.solve(rhs, initial_guess=guess)
            old, latest = latest, sol
            solved.append(sol)
        meta = {'seconds': perf_counter()-start, 'setup_seconds': setup,
                'iterations': [r['iterations'] for r in solver.records],
                'summary': solver.summary()}
    finally:
        solver.close()
    return meta, np.stack(solved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = new_directory(args.output)
    cases = [Config(cells=n, dt=.005/n, steps=8, warm_start=True,
                    wall_grading=g, x_waves=wx, y_waves=wy)
             for n, (wx, wy) in [(57, (2, 1)), (85, (1, 2))] for g in (0., 1.65)]
    write_json(out/'design.json', {'training_sizes': SIZES, 'training_grades': GRADES,
                                   'test': [asdict(cfg) for cfg in cases], 'modes': MODES,
                                   'screen': 'Warm PCG on all projected numerical RHS; identical tolerances. '
                                             'Advance to isolated full timing only with credible Krylov/cost '
                                             'advantage over strongest conventional method.'})
    start = perf_counter()
    model = out / 'spectral.npz'
    fit_model(model, SIZES, GRADES)
    write_json(out/'training.json', {'offline_seconds': perf_counter()-start})
    for cfg in cases:
        _, _, (matrices, sequences) = simulate(cfg, 'pyamg', capture=True, structured=True)
        d = Discretization(cfg)
        # Independently assembled test matrix must numerically match every
        # recorded load's matrix before reusing those loads with the policies.
        delta = d.pressure_matrix - matrices['pressure']
        if delta.nnz and np.max(abs(delta.data)) > 1e-13:
            raise ValueError('Pressure operator differs from recorded system')
        results = {}
        for m in MODES:
            results[m], sols = run(d, sequences['pressure'], m, model)
            if m == 'amg':
                reference = sols
            err = float(np.max(abs(sols-reference)))
            if not np.isfinite(err) or err > 1e-5:
                raise ValueError(f'{m}: pressure solution differs by {err}')
            results[m]['max_difference'] = err
        write_json(out/f'case-{cfg.cells}-g{cfg.wall_grading:g}.json',
                   {'config': asdict(cfg), 'results': results})
        print(cfg.cells, cfg.wall_grading, {m: sum(r['iterations']) for m, r in results.items()}, flush=True)


if __name__ == '__main__':
    main()

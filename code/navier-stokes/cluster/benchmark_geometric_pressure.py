"""Time learned and algebraically minimized pressure interpolation in full simulations."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_pressure_space import compare
from ns_amg.fem import Config, simulate
from ns_amg.geometric_pressure import make_factory, train
from ns_amg.pipeline import new_directory, write_json, versions

METHODS = ('baseline', 'bilinear', 'minimized', 'lookup', 'ann')
TRAINING = [(c, g) for c in (10, 17, 24, 32) for g in (0., .75, 1.25, 2.)]


def time_flow(cfg, path, method, entries=16):
    start = perf_counter()
    factory = make_factory('exact' if method == 'baseline' else method, path, entries=entries)
    report, fields, _ = simulate(cfg, 'pyamg', structured=True, preconditioner_factory=factory)
    return {'seconds': perf_counter() - start, 'linear': report['linear'],
            'selection_seconds': report['selection_seconds'],
            'diagnostics': report['diagnostics']}, {k: fields[k] for k in ('u', 'v', 'p')}


def check(runs, fields):
    # Reuse the pressure study's field and per-time-step projection criteria.
    compare({**runs, 'linear': runs['baseline']}, {**fields, 'linear': fields['baseline']})


def fit_support(path, steps):
    """Fit each method's interpolation budget on training-only warm solves."""
    rng = np.random.default_rng(494)
    budgets = (2, 4, 8, 16)
    costs = {}
    for m in ('minimized', 'lookup', 'ann'):
        samples = {k: [] for k in budgets}
        for n, g in ((24, 0.), (24, 2.), (32, 0.), (32, 2.)):
            cfg = Config(cells=n, dt=.005/n, wall_grading=g, steps=steps, warm_start=True)
            times = {k: [] for k in budgets}
            for rep in range(3):
                for k in rng.permutation(budgets):
                    r, _ = time_flow(cfg, path, m, int(k))
                    if rep:
                        times[k].append(r['selection_seconds']['pressure'] + r['linear']['pressure']['solve_seconds'])
            for k in budgets:
                samples[k].append(np.median(times[k]) / np.median(times[16]))
        costs[m] = {k: float(np.mean(v)) for k, v in samples.items()}
    return {m: min(v, key=v.get) for m, v in costs.items()}, costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--meshes', type=int, nargs='+', default=[46, 74])
    parser.add_argument('--gradings', type=float, nargs='+', default=[0., 1.7])
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--fit-support', action='store_true',
                        help='Choose 2/4/8/16 entries on training cases independently per method.')
    args = parser.parse_args()
    if {c for c, _ in TRAINING}.intersection(args.meshes) or args.rounds < 1:
        parser.error('Require held-out test meshes and positive repeats')
    out = new_directory(args.output)
    model = out / 'interpolation.npz'
    start = perf_counter()
    train(model, TRAINING)
    support, costs = fit_support(model, args.steps) if args.fit_support else ({}, {})
    write_json(out / 'design.json', {'training': TRAINING, 'test_meshes': args.meshes,
               'test_gradings': args.gradings, 'steps': args.steps, 'rounds': args.rounds,
               'training_seconds': perf_counter()-start, 'backend': versions('pyamg'),
               'methods': METHODS, 'support': support, 'training_costs': costs})
    rng = np.random.default_rng(153)
    for mesh in args.meshes:
        for grading in args.gradings:
            cfg = Config(cells=mesh, wall_grading=grading, dt=.005/mesh,
                         steps=args.steps, warm_start=True)
            for method in METHODS:
                time_flow(cfg, model, method, support.get(method, 16))
            rounds = []
            for r in range(args.rounds):
                if r % len(METHODS) == 0:
                    order = rng.permutation(METHODS)
                sequence = np.roll(order, r % len(METHODS)).tolist()
                runs, fields = {}, {}
                for name in sequence:
                    runs[name], fields[name] = time_flow(cfg, model, name, support.get(name, 16))
                check(runs, fields)
                rounds.append({'order': sequence, 'runs': runs})
                write_json(out / f'case-{mesh}-g{grading:g}.json', {'config': asdict(cfg), 'rounds': rounds})
                print(mesh, grading, r+1, {m: round(runs[m]['seconds'], 4) for m in METHODS}, flush=True)


if __name__ == '__main__':
    main()

"""Time fixed-support bootstrap pressure interpolation on unseen meshes."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_geometric_pressure import check
from ns_amg.bootstrap_pressure import make_factory, train
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions, write_json

METHODS = ('baseline', 'bilinear', 'nearest', 'interpolated', 'bootstrap', 'ann')
TRAINING = [(cells, grading) for cells in (10, 17, 24, 32)
            for grading in (0., .75, 1.25, 2.)]


def measure(cfg, method, model_path):
    start = perf_counter()
    factory = make_factory(method, model_path)
    report, fields, _ = simulate(cfg, 'pyamg', structured=True, preconditioner_factory=factory)
    return {'seconds': perf_counter()-start, 'selection_seconds': report['selection_seconds'],
            'linear': report['linear'], 'diagnostics': report['diagnostics']}, {
                k: fields[k] for k in ('u', 'v', 'p')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--meshes', nargs='+', type=int, default=[58, 86])
    parser.add_argument('--gradings', nargs='+', type=float, default=[0., 1.55])
    parser.add_argument('--rounds', type=int, default=len(METHODS))
    parser.add_argument('--steps', type=int, default=24)
    args = parser.parse_args()
    if {k for k, _ in TRAINING}.intersection(args.meshes) or args.rounds < 1:
        parser.error('Require held-out mesh sizes and positive rounds')
    out = new_directory(args.output)
    model = out / 'bootstrap.npz'
    start = perf_counter()
    train(model, TRAINING)
    write_json(out / 'design.json', {'training': TRAINING, 'test_meshes': args.meshes,
                                     'test_gradings': args.gradings, 'methods': METHODS,
                                     'steps': args.steps, 'repeats': args.rounds,
                                     'backend': versions('pyamg'), 'offline_seconds': perf_counter()-start})
    rng = np.random.default_rng(271)
    for n in args.meshes:
        for g in args.gradings:
            cfg = Config(cells=n, wall_grading=g, dt=.005/n, steps=args.steps, warm_start=True)
            for m in METHODS:
                measure(cfg, m, model)
            rounds = []
            for i in range(args.rounds):
                if i % len(METHODS) == 0:
                    order = rng.permutation(METHODS)
                sequence = np.roll(order, i % len(METHODS)).tolist()
                runs, fields = {}, {}
                for m in sequence:
                    runs[m], fields[m] = measure(cfg, m, model)
                check(runs, fields)
                rounds.append({'order': sequence, 'runs': runs})
                write_json(out / f'case-{n}-g{g:g}.json', {'config': asdict(cfg), 'rounds': rounds})
                print(n, g, i+1, {m: round(runs[m]['seconds'], 4) for m in METHODS}, flush=True)


if __name__ == '__main__':
    main()

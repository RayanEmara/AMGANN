"""Compare exact AMG and geometry-conditioned sparse pressure preconditioners."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions, write_json
from ns_amg.pressure_pc import pressure_factory, train

MODES = ('exact', 'fv5', 'fv9', 'constant', 'ann')
TRAIN = [(c, g) for c in (8, 14, 21) for g in (0., 1., 2.)]


def timed(cfg, backend, mode, model_path):
    start = perf_counter()
    factory = pressure_factory(mode, model_path)
    report, fields, _ = simulate(cfg, backend, structured=True, preconditioner_factory=factory)
    return ({'seconds': perf_counter() - start, 'linear': report['linear'],
             'selection_seconds': report['selection_seconds']}, fields)


def benchmark(output, cfg, backend, model, repeats, rng):
    for mode in MODES:
        timed(cfg, backend, mode, model)
    rounds = []
    base_order = rng.permutation(MODES)
    for i in range(repeats):
        order = np.roll(base_order, i).tolist()
        results = {}
        fields = {}
        for mode in order:
            results[mode], fields[mode] = timed(cfg, backend, mode, model)
        for mode in MODES[1:]:
            differences = {k: float(np.abs(fields[mode][k] - fields['exact'][k]).max())
                           for k in ('u', 'v', 'p')}
            if not np.isfinite(list(differences.values())).all() or (
                    max(differences['u'], differences['v']) > 1e-6 or differences['p'] > 1e-5):
                raise RuntimeError(f'{mode} field disagreement: {differences}')
            results[mode]['field_differences'] = differences
        rounds.append({'order': order, 'runs': results})
        write_json(output / f'case-{cfg.cells}-g{cfg.wall_grading:g}.json',
                   {'config': asdict(cfg), 'rounds': rounds})
        print(cfg.cells, cfg.wall_grading, i + 1, {m: round(results[m]['seconds'], 4)
                                                  for m in MODES}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backend', choices=('pyamg', 'petsc-cuda'), default='pyamg')
    parser.add_argument('--meshes', type=int, nargs='+', default=[42, 68])
    parser.add_argument('--gradings', type=float, nargs='+', default=[0., 1.6])
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if {c for c, _ in TRAIN}.intersection(args.meshes):
        parser.error('Training meshes must be separate from test meshes')
    out = new_directory(args.output)
    path = out / 'conductances.npz'
    start = perf_counter()
    train(path, TRAIN)
    write_json(out / 'design.json', {'training': TRAIN, 'test_meshes': args.meshes,
                                     'test_gradings': args.gradings, 'steps': args.steps,
                                     'modes': MODES, 'backend': versions(args.backend),
                                     'training_seconds': perf_counter() - start})
    rng = np.random.default_rng(831)
    for n in args.meshes:
        for g in args.gradings:
            cfg = Config(cells=n, wall_grading=g, dt=.005/n, steps=args.steps, warm_start=True)
            benchmark(out, cfg, args.backend, path, args.repeats, rng)

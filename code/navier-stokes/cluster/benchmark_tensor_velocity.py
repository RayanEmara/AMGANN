"""End-to-end tensor pressure and frozen polynomial velocity comparison on separable meshes."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_pressure_space import compare
from benchmark_warped_thresholds import save
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions
from ns_amg.spectral_pressure import pressure_inverse
from ns_amg.velocity_polynomial import VelocityPolynomial

MODES = ('stock', 'tensor', 'ann', 'sampled', 'chebyshev', 'table')
CONTROLS = ('sampled', 'chebyshev', 'table')
MODEL_HASH = 'd25cfac69bef74d6f936dacc870f603205290ace6db3a6edc9bc613c1c466a4d'
CASES = [Config(cells=n, dt=dt, viscosity=nu, wall_grading=g, x_waves=x, y_waves=1,
                steps=24, warm_start=True, rtol=1e-9)
         for n in (59, 87) for nu, g, x, dt in ((.04, 0., 1, .00018), (.22, 1.3, 2, .00009))]
SEED = 4531


def measure(cfg, mode, model):
    start = perf_counter()
    vel = None if mode in ('stock', 'tensor') else VelocityPolynomial(mode, model)

    def factory(d, role, matrix):
        if role == 'pressure':
            return pressure_inverse(d, 'exact-tensor')
        if vel is not None:
            return vel.bind(d, role, matrix)
        return None

    report, fields, _ = simulate(cfg, 'pyamg', structured=True, guess_policy=vel,
                                 preconditioner_factory=None if mode == 'stock' else factory)
    wall = perf_counter()-start
    lin = report['linear']
    if report['config'] != asdict(cfg) or len(report['diagnostics']) != cfg.steps:
        raise ValueError('Solver configuration or number of steps changed')
    if lin['velocity']['solves'] != 2*cfg.steps or lin['pressure']['solves'] != cfg.steps+1:
        raise ValueError('A required velocity or pressure solve was skipped')
    if lin['velocity']['theta'] != .5 or lin['velocity']['preconditioner'] != 'ruge-stuben':
        raise ValueError('Velocity AMG settings changed')
    if mode == 'stock' and lin['pressure']['theta'] != .5:
        raise ValueError('Baseline pressure threshold changed')
    if mode != 'stock' and (lin['pressure']['preconditioner'] != 'custom-cycle'
                            or lin['pressure']['iterations'] > cfg.steps+1):
        raise ValueError('Exact tensor pressure preconditioner failed')
    return {'seconds': wall, 'selection_seconds': report['selection_seconds'],
            'assembly_seconds': report['assembly_seconds'], 'linear': lin,
            'diagnostics': report['diagnostics']}, {k:fields[k] for k in ('u','v','p')}


def summarize(cases):
    per_case = {}
    medians, means = [], []
    for name, rounds in cases.items():
        times = np.array([[r['runs'][m]['seconds'] for m in MODES] for r in rounds])
        medians.append(np.median(times, axis=0))
        means.append(times.mean(axis=0))
        med = dict(zip(MODES, np.median(times, axis=0)))
        best = min(CONTROLS, key=med.get)
        per_case[name] = {'median_seconds': med, 'mean_seconds': dict(zip(MODES, times.mean(axis=0))),
            'best_velocity_control': best, 'pressure_only_reduction': 1-med['tensor']/med['stock'],
            'ann_marginal_reduction': 1-med['ann']/med['tensor'],
            'ann_vs_best_velocity_control': 1-med['ann']/med[best],
            'ann_vs_stock': 1-med['ann']/med['stock'], 'ann_paired_wins': {
                m: int(np.count_nonzero(times[:,2] < times[:,j])) for j,m in enumerate(MODES) if j != 2}}
    medians, means = np.array(medians), np.array(means)
    global_ctrl = CONTROLS[np.log(medians[:,3:]/medians[:,1:2]).mean(axis=0).argmin()]
    ratios = {'tensor_vs_stock': medians[:,1]/medians[:,0], 'ann_vs_stock': medians[:,2]/medians[:,0],
              'ann_vs_tensor': medians[:,2]/medians[:,1], 'ann_vs_best_per_case_control': medians[:,2]/medians[:,3:].min(axis=1),
              'ann_vs_best_global_control': medians[:,2]/medians[:,MODES.index(global_ctrl)]}
    return {'per_case': per_case, 'best_global_velocity_control': global_ctrl,
            'mean_seconds_all_rounds_equal_case': dict(zip(MODES, means.mean(axis=0))),
            'reductions_as_fractions': {k:{'geometric_mean': 1-np.exp(np.log(v).mean()),
                                           'arithmetic_mean': 1-v.mean(), 'median': 1-np.median(v)}
                                       for k,v in ratios.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    out = new_directory(args.output)
    model = args.model
    digest = sha256(model.read_bytes()).hexdigest()
    source = json.loads((model.parent/'design.json').read_text())
    training = [Config(**x) for x in source['training']]
    if (digest != MODEL_HASH or {c.cells for c in training} != {20,32,48,72}
            or {c.cells for c in training}.intersection(c.cells for c in CASES)
            or len(training) != 12 or any(c.steps != 24 or c.dt != .00018 or c.wall_grading
                                         or not c.warm_start for c in training)
            or {c.viscosity for c in training} != {.015,.1,.5}):
        raise ValueError('Frozen artifact or training design changed')
    rounds = len(MODES)
    save(out/'design.json', {'model_sha256':digest, 'source_model':str(model),
         'training':[asdict(c) for c in training], 'source_training_report':json.loads((model.parent/'training.json').read_text()),
         'cases':[asdict(c) for c in CASES], 'modes':MODES, 'rounds':rounds, 'backend':versions('pyamg'),
         'seed':SEED, 'physics':'same Q2/Q1 structured quadrature on uniform and rectangular y-graded meshes',
         'timing':'One untimed warm-up per arm per case. Six position/carryover-balanced paired full simulations. '
                  'All mesh setup, pressure setup, velocity model load, inference, residual checks, diagnostics, and solve included. '
                  'Exact pressure is the original pinned Schur solved by CG with an exact separable preconditioner.',
         'primary':'Equal-case geometric mean of full-simulation median ratios. Also report arithmetic and median reductions. '
                   'Compare ANN to tensor-only and strongest per-case and globally fixed matched controls.'})
    rng = np.random.default_rng(SEED)
    all_records = {}
    for cfg in CASES:
        for mode in rng.permutation(MODES):
            measure(cfg, mode, model)
        records = []
        name = f'case-{cfg.cells}-g{cfg.wall_grading:g}'
        names = rng.permutation(MODES)
        for offset in rng.permutation(rounds):
            order = names[(np.array([0,1,5,2,4,3])+offset)%rounds].tolist()
            runs, fields = {}, {}
            for m in order:
                runs[m],fields[m] = measure(cfg,m,model)
            compare({**runs,'linear':runs['stock']}, {**fields,'linear':fields['stock']})
            records.append({'order':order,'runs':runs})
            save(out/f'{name}.json', {'config':asdict(cfg),'rounds':records})
        all_records[name] = records
        print(name,{m:round(np.median([r['runs'][m]['seconds'] for r in records]),4) for m in MODES},flush=True)
    save(out/'summary.json', summarize(all_records))


if __name__ == '__main__':
    main()

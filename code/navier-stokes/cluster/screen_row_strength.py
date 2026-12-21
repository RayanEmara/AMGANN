"""Search row-threshold policies and independently remeasure finalists on training loads."""
import argparse
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from benchmark_warped_thresholds import save, simulate_case
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory
from ns_amg.row_strength import hierarchy, policy

THETAS = (.025, .1, .3, .5, .7, .9)
TRAIN = [(n, warp, nu) for n in (16, 29, 44) for warp, nu in (
    (.2, .02 if n == 29 else .24), (.85, .24 if n == 29 else .02))]
SEED = 7344
ROLES = ('velocity', 'pressure')


def initial(rng):
    specs = [{'type': 'scalar', 'theta': k} for k in THETAS]
    for col, cut in ((0, 0), (1, -.4), (2, -.5)):
        for low, high in ((.1, .7), (.7, .1), (.025, .3), (.3, .025)):
            specs.append({'type': 'stump', 'column': col, 'cut': cut, 'low': low, 'high': high})
    for _ in range(8):
        specs.append({'type': 'linear', 'bias': float(rng.uniform(.15,.6)),
                      'weights': rng.normal(0, .38, 3).tolist()})
    for _ in range(10):
        specs.append({'type': 'nn', 'w1': rng.normal(0, 1.3, (4,3)).tolist(),
                      'b1': rng.normal(0, .5, 4).tolist(), 'w2': rng.normal(0, .32, 4).tolist(),
                      'bias': float(rng.uniform(.15, .6))})
    return specs


def mutate(spec, rng):
    out = dict(spec)
    for key, sigma in [('w1', .35), ('b1', .18), ('w2', .12), ('weights', .15), ('bias', .08)]:
        if key in spec:
            original = np.array(spec[key])
            out[key] = (original + rng.normal(0, sigma, original.shape)).tolist()
    return out


def measure(a, sequence, cfg, role, spec):
    start = perf_counter()
    if spec['type'] == 'scalar':
        solver = AMGSolver(a, spec['theta'], 'pyamg', cfg.rtol)
    else:
        ml = hierarchy(a, policy(spec))
        solver = AMGSolver(a, .5, 'pyamg', cfg.rtol, preconditioning_matrix=ml.aspreconditioner())
    hist = [[], []] if role == 'velocity' else [[]]
    try:
        for i, rhs in enumerate(sequence):
            h = hist[i%len(hist)]
            guess = None if not h else h[-1]
            if len(h) == 2:
                guess = 2*guess - h[0]
            h.append(solver.solve(rhs, initial_guess=guess))
            if len(h) > 2:
                h.pop(0)
        iterations = solver.summary()['iterations']
    finally:
        solver.close()
    return perf_counter()-start, iterations


def collect(specs, bank, rng, ids, rounds):
    for rec in bank:
        times, counts, failures = rec['seconds'], rec['iterations'], rec['failures']
        options = list(ids(rec))
        for _ in range(rounds):
            for j in rng.permutation(options):
                j = int(j)
                if j in failures:
                    continue
                try:
                    s, its = measure(rec['a'], rec['rhs'], rec['cfg'], rec['role'], specs[j])
                except RuntimeError as exc:
                    if j == 3 or not str(exc).startswith('CG failed'):
                        raise
                    failures[j] = str(exc)
                    continue
                times.setdefault(j, []).append(s)
                counts[j] = its


def cost(rec, j):
    if j in rec['failures'] or j not in rec['seconds']:
        return float('inf')
    return float(np.median(rec['seconds'][j]))


def role_ranks(bank, specs, role, family):
    def score(j):
        records = [r for r in bank if r['role'] == role]
        return np.mean([cost(r,j)/cost(r,3) for r in records])
    return sorted((j for j,s in enumerate(specs) if s['type'] == family), key=score)


def deployable_comparison(frozen, records):
    """Freeze a single simple rule per role using scout timings only."""
    simple = {}
    for role in ROLES:
        rows = [r for r in frozen['shortlists'] if r['role'] == role]
        candidates = [j for j, s in enumerate(frozen['policies']) if s['type'] != 'nn'
                      and all(str(j) in r['scout'] for r in rows)]
        simple[role] = min(candidates, key=lambda j: np.mean([
            r['scout'][str(j)]/r['scout']['3'] for r in rows]))
    case_ratios = []
    for i in range(len(TRAIN)):
        pair = [r for r in records if r['case'] == i]
        wall = np.median(pair[0]['wall'])
        costs = [wall, wall]
        for r in pair:
            role = r['role']
            for k, j in enumerate((simple[role], frozen['per_role'][role]['nn'])):
                costs[k] += np.median(r['seconds'][str(j)]) - np.median(r['seconds']['3'])
        case_ratios.append(float(costs[1]/costs[0]))
    return {'simple': simple, 'ann_to_simple_ratios': case_ratios,
            'estimated_ann_gain_vs_simple': float(1-np.exp(np.log(case_ratios).mean()))}


def screen(bank, specs, finalists, rng):
    projections = []
    details = []
    for i in range(len(TRAIN)):
        pair = [r for r in bank if r['case'] == i]
        representative = np.median(pair[0]['wall'])
        samples = [np.full(501, representative) for _ in range(5)]
        for r in pair:
            finite = {j for j in r['seconds'] if j not in r['failures']}
            base = np.asarray(r['seconds'][3])
            idx = rng.integers(len(base), size=(500, len(base)))
            def sample(j):
                values = np.asarray(r['seconds'][j])
                return np.r_[np.median(values), np.median(values[idx], axis=1)]
            costs = {j: sample(j) for j in finite}
            scalar = [j for j in finite if specs[j]['type'] == 'scalar']
            simple = [j for j in finite if specs[j]['type'] != 'nn']
            nets = [j for j in finite if specs[j]['type'] == 'nn']
            best = lambda inds: min(inds, key=lambda j: costs[j][0])
            model = finalists[r['role']]['nn']
            # If the fixed-per-role ANN failed numerically, report that policy
            # as failed; use only finite per-case methods in the optimistic screen.
            fixed_nn = costs[model] if model in finite else np.full(501, np.inf)
            for dst, val in zip(samples, [costs[3], costs[best(scalar)], costs[best(simple)],
                                          np.min(list(costs.values()), axis=0), fixed_nn]):
                dst += val - costs[3]
            details.append({'case': i, 'role': r['role'], 'fixed_seconds': costs[3][0],
                            'best_scalar': best(scalar), 'best_simple': best(simple),
                            'best_neural': best(nets) if nets else None, 'global_nn': model,
                            'seconds': {j: v[0] for j,v in costs.items()}, 'iterations': r['iterations'],
                            'failures': r['failures']})
        projections.append(np.array(samples))
    values = np.array(projections)
    if np.any(values <= 0):
        raise ValueError('Replay/full wall sums inconsistent')
    results = {}
    for index, name in ((3, 'casewise_best_any'), (4, 'fitted_nn')):
        stats = {}
        for k, baseline in enumerate(('fixed', 'best_scalar', 'best_simple')):
            ratios = values[:, index, :]/values[:, k, :]
            if not np.isfinite(ratios).all():
                stats[baseline] = None
                continue
            cases = rng.integers(len(TRAIN), size=(len(TRAIN), 500))
            boot = 1-np.exp(np.log(np.take_along_axis(ratios[:,1:], cases, axis=0)).mean(axis=0))
            stats[baseline] = {'gain': float(1-np.exp(np.log(ratios[:,0]).mean())),
                               'q05_q95': np.quantile(boot,[.05,.95]).tolist()}
        results[name] = stats
    return {'estimated_full_time': results, 'roles': details, 'continue': bool(
        results['casewise_best_any']['fixed']['q05_q95'][1] >= .10
        and results['casewise_best_any']['best_simple']['q05_q95'][1] >= .02)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    out = new_directory(args.out)
    rng = np.random.default_rng(SEED)
    specs = initial(rng)
    save(out/'design.json', {'train': TRAIN, 'test_if_qualified': [(39, .4, .055), (39, .72, .33),
               (64, .4, .055), (64, .72, .33)], 'steps': 24, 'dt': '.0025/cells', 'seed': SEED,
               'initial_policies': specs, 'mutations': '4 children each from best linear and NN per role',
               'features': ['effective number of neighbors', 'offdiagonal sum / diagonal', 'positive coupling fraction'],
               'repeats': 'one scout, then 5 independent repeats per finalist',
               'gate': 'optimistic casewise winner q95 >=10% end-to-end vs .5 and >=2% vs best per-case scalar/stump/linear; only measured bank is bounded'})
    bank = []
    for i,(n, strength, nu) in enumerate(TRAIN):
        cfg = Config(cells=n, dt=.0025/n, steps=24, viscosity=nu, warm_start=True)
        from dataclasses import asdict
        case = {'config': asdict(cfg), 'strength': strength}
        report, _, (mat, seq) = simulate_case(case, capture=True)
        wall = [simulate_case(case)[0]['seconds'] for _ in range(3)]
        for role in ROLES:
            bank.append({'case': i, 'cfg': cfg, 'role': role, 'a': mat[role], 'rhs': seq[role],
                         'wall': wall, 'seconds': {}, 'iterations': {}, 'failures': {}})
    collect(specs, bank, rng, lambda _:range(len(specs)), 1)
    start = len(specs)
    children = {}
    for role in ROLES:
        children[role] = []
        for family in ('linear','nn'):
            best = role_ranks(bank, specs, role, family)[0]
            for _ in range(4):
                children[role].append(len(specs))
                specs.append(mutate(specs[best], rng))
    collect(specs, bank, rng, lambda r: children[r['role']], 1)
    frozen = {role: {f: role_ranks(bank,specs,role,f)[0] for f in ('stump','linear','nn')}
              for role in ROLES}
    for r in bank:
        candidates = list(range(start))+children[r['role']]
        ids = set(range(len(THETAS))) | set(frozen[r['role']].values())
        for family in ('stump','linear','nn'):
            good = [j for j in candidates if specs[j]['type'] == family and np.isfinite(cost(r,j))]
            ids.update(sorted(good,key=lambda j:cost(r,j))[:3])
        r['reevaluate'] = sorted(ids)
        r['scout'] = {j: cost(r,j) for j in candidates if np.isfinite(cost(r,j))}
        r['seconds'] = {}
    save(out/'frozen.json', {'policies': specs, 'per_role': frozen,
         'shortlists': [{'case':r['case'],'role':r['role'],'ids':r['reevaluate'],'scout':r['scout']} for r in bank]})
    collect(specs, bank, rng, lambda r:r['reevaluate'], 5)
    save(out/'measurements.json', [{k:v for k,v in r.items() if k in
                ('case','role','wall','seconds','iterations','failures')} for r in bank])
    save(out/'deployable-control.json', deployable_comparison(
        json.loads((out/'frozen.json').read_text()), json.loads((out/'measurements.json').read_text())))
    result = screen(bank, specs, frozen, rng)
    save(out/'screen.json', result)
    print(json.dumps(result['estimated_full_time'],indent=2),flush=True)


if __name__ == '__main__':
    main()

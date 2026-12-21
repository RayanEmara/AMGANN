"""Training-only cost/headroom screen of a learned coarse-to-fine pressure guess."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_warped_thresholds import save, simulate_case
from ns_amg.coarse_pressure_guess import CoarseGuess, fit, local_correction
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions
from ns_amg.pressure_recycling import PressureRecycling

TRAIN = [(n, amp, nu, wx, wy) for n in (20,34,50) for amp,nu,wx,wy in
         ((.25,.035,1,1), (.80,.25,2,1))]
METHODS = ('fixed','bilinear','cubic','diagonal','linear','ann','fischer')
SEED = 491


def replay(rec, mode, model, examples=None):
    a, sequence, cfg = rec['a'], rec['seq'], rec['cfg']
    start = perf_counter()
    # Charge loading and all preprocessing once per simulated trajectory.
    if mode in ('linear','ann'):
        with np.load(model, allow_pickle=False) as f:
            weights = {k:f[k] for k in f if mode == 'ann' or k.startswith('linear')}
    geometry = None
    if mode not in ('fixed','fischer'):
        geometry = CoarseGuess(a,cfg.cells,high_order=mode in ('cubic','linear','ann','collect'))
    recycler = PressureRecycling('fischer',max_rank=cfg.steps+1) if mode == 'fischer' else None
    if recycler is not None:
        recycler.bind(None,'pressure',a)
    solver = AMGSolver(a,.5,'pyamg',cfg.rtol)
    setup = perf_counter()-start
    history, solutions, initial_norms = [], [], []
    common = 0.
    rng = np.random.default_rng(168)
    try:
        for rhs in sequence:
            if recycler is not None:
                guess = recycler.predict('p',rhs)
            else:
                guess = None if not history else history[-1]
                if len(history) == 2:
                    guess = 2*history[-1]-history[-2]
            if geometry is not None:
                tic = perf_counter()
                residual, coarse = geometry.coarse_solve(rhs,guess)
                common += perf_counter()-tic
                base = geometry.p @ coarse
                update = base
                if mode == 'cubic':
                    update = geometry.p3 @ coarse
                elif mode == 'diagonal':
                    update = base + .7*geometry.inv_diag*(residual - a@base)
                elif mode in ('linear','ann','collect'):
                    x, scale = geometry.features(residual,coarse,base)
                    if mode != 'collect':
                        update = base+local_correction(x,scale,geometry.rowtype,weights,mode=='ann')
                # Collection uses the ordinary warm baseline so fine targets
                # do not depend on the fidelity of any candidate predictor.
                if mode != 'collect':
                    guess = update if guess is None else guess+update
            solution = solver.solve(rhs,initial_guess=guess)
            if mode == 'collect':
                target = solution-base if guess is None else solution-guess-base
                ids = rng.choice(len(rhs),min(512,len(rhs)),replace=False)
                examples.append((x[ids],target[ids]/scale,geometry.rowtype[ids]))
            if recycler is not None:
                recycler.observe('p',rhs,solution)
            history = (history+[solution])[-2:]
            solutions.append(solution)
            initial_norms.append(guess)
        seconds = perf_counter()-start
        stats = solver.summary()
    finally:
        solver.close()
    # Quality diagnostics outside timer, equally for all modes. The production
    # solver's required full residual verification already ran inside the timer.
    ratio = [np.linalg.norm(r if g is None else r-a@g)/max(np.linalg.norm(r),1e-30)
             for r,g in zip(sequence,initial_norms)]
    return {'seconds':seconds,'setup_seconds':setup,'common_coarse_apply_seconds':common,
            'initial_relative_residual':ratio, 'krylov_iterations':[r['iterations'] for r in solver.records],
            'linear':stats}, np.stack(solutions)


def summarize(records):
    projected, work, res, floors = [], [], [], []
    for rec in records:
        wall = np.median(rec['walls'])
        rs = rec['rounds']
        elapsed = np.array([np.median([r[m]['seconds'] for r in rs]) for m in METHODS])
        projected.append(wall+elapsed-elapsed[0])
        work.append([sum(rs[0][m]['krylov_iterations']) for m in METHODS])
        res.append([np.median(rs[0][m]['initial_relative_residual']) for m in METHODS])
        # Optimistic runtime floor: pay baseline fine hierarchy setup, coarse
        # setup, residual/restriction/coarse solve; assume prolongation,
        # inference, verification and every remaining fine solve cost zero.
        floor = np.median([r['bilinear']['setup_seconds']+r['bilinear']['common_coarse_apply_seconds'] for r in rs])
        floors.append(wall+floor-elapsed[0])
    projected = np.array(projected)
    best = projected[:,[0,1,2,3,4,6]].min(axis=1)
    reduction = lambda ratio:float(1-np.exp(np.log(ratio).mean()))
    return {'projected_full_seconds':projected.tolist(), 'pressure_iterations':work,
        'median_initial_relative_residual':res,
        'ann_vs_fixed':reduction(projected[:,5]/projected[:,0]),
        'ann_vs_casewise_best_control':reduction(projected[:,5]/best),
        'ann_vs_each':{m:reduction(projected[:,5]/projected[:,i]) for i,m in enumerate(METHODS)},
        'optimistic_zero_fine_work_vs_best_control':reduction(np.array(floors)/best),
        'continue':reduction(projected[:,5]/projected[:,0])>=.10 and reduction(projected[:,5]/best)>=.02}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    out = new_directory(args.output)
    save(out/'design.json', {'train':TRAIN, 'test_if_qualified':[(42,.40,.08,1,2),(64,.66,.18,2,1)],
         'modes':METHODS, 'backend':versions('pyamg'), 'steps':24, 'repeats':4,'seed':SEED,
         'gate':'Real fine AMG-CG and mandatory checks; advance only if fit on training cases projects >=10% E2E vs fixed warm and >=2% over best casewise control.',
         'coarse':'One Q1 logical Galerkin correction per pressure RHS: Ac=P.T A P and rc=P.T residual. Pinned sparse LU once per trajectory; finest matrix and AMG settings unchanged.',
         'fit':'Nonlinear 12-hidden-unit odd tanh patch model on top of ridge regression separately per grid parity. Actual converged training pressures, individual RHS scaling, 512 sampled nodes per step.',
         'timing':'Baseline full-simulation median plus measured difference of warm pressure replay. Model loading, coarse setup, fine AMG setup, extrapolation, inference, residual certification and solves charged.'})
    examples, bank = [], []
    start_collect = perf_counter()
    model = out/'patch.npz'
    for n,s,nu,x,y in TRAIN:
        cfg=Config(cells=n,dt=.0025/n,viscosity=nu,x_waves=x,y_waves=y,steps=24,warm_start=True)
        case={'config':asdict(cfg),'strength':s}
        baseline,_,(matrices,sequences)=simulate_case(case,capture=True)
        rec={'case':case,'cfg':cfg,'a':matrices['pressure'],'seq':sequences['pressure'],
             'walls':[simulate_case(case)[0]['seconds'] for _ in range(3)]}
        _,rec['reference']=replay(rec,'collect',model,examples)
        bank.append(rec)
    collect_seconds=perf_counter()-start_collect
    tic=perf_counter()
    fit(examples,model)
    save(out/'training.json', {'collection_seconds_including_baseline_walls':collect_seconds,
             'fit_seconds':perf_counter()-tic,'pressure_solves':len(examples),
             'training_rows':sum(len(x) for x,_,_ in examples)})
    rng=np.random.default_rng(SEED)
    compact=[]
    for i,rec in enumerate(bank):
        rounds=[]
        for rep in range(5):
            runs={}
            for mode in rng.permutation(METHODS):
                r,sols=replay(rec,mode,model)
                diff=float(np.abs(sols-rec['reference']).max())
                if not np.isfinite(diff) or diff>1e-5:
                    raise ValueError(f'{mode} pressure disagreement {diff}')
                r['max_pressure_difference']=diff
                runs[mode]=r
            if rep:
                rounds.append(runs)
        item={'case':rec['case'],'walls':rec['walls'],'rounds':rounds}
        compact.append(item)
        save(out/f'train-{i}.json',item)
        print(i, {m:sum(rounds[0][m]['krylov_iterations']) for m in METHODS},flush=True)
    report=summarize(compact)
    save(out/'screen.json',report)
    print({k:v for k,v in report.items() if k.startswith('ann_vs') or k=='continue'},flush=True)


if __name__=='__main__':
    main()

"""Screen multiscale convolutional pressure warm starts against matched conventional corrections."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from benchmark_warped_thresholds import save, simulate_case
from ns_amg.coarse_pressure_guess import CoarseGuess
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.multiscale_pressure import Inference,lift,metric_channels,tensor_matrix,train
from ns_amg.pipeline import new_directory,versions
from ns_amg.pressure_recycling import PressureRecycling
from ns_amg.warped_mesh import warped_mesh
from ns_amg.warped_transfer import logical_inverse

FIT=[(n,s,nu,x,y) for n in (18,28,40) for s,nu,x,y in ((.2,.045,1,1),(.7,.22,2,1))]
VALID=[(n,s,nu,x,y) for n in (24,36) for s,nu,x,y in ((.35,.08,1,2),(.60,.16,2,2))]
RESERVED=[(n,s,nu,x,y) for n in (46,62) for s,nu,x,y in ((.28,.06,3,1),(.64,.18,1,3))]
METHODS=('original','fischer','vcycle','coarse','logical','linear','unet','oracle')
STEPS=650


def bank(case):
    n,s,nu,x,y=case
    cfg=Config(cells=n,dt=.0025/n,viscosity=nu,steps=24,warm_start=True,x_waves=x,y_waves=y)
    c={'config':asdict(cfg),'strength':s}
    _,_,(a,seq)=simulate_case(c,capture=True)
    walls=[simulate_case(c)[0]['seconds'] for _ in range(3)]
    return {'a':a['pressure'],'seq':seq['pressure'],'case':c,'cfg':cfg,'walls':walls}


def replay(rec,mode,out,*,collect=False):
    a,seq,cfg=rec['a'],rec['seq'],rec['cfg']
    start=perf_counter()
    solver=AMGSolver(a,.5,'pyamg',cfg.rtol)
    projector=PressureRecycling('fischer',max_rank=cfg.steps+1) if mode!='original' else None
    if projector:
        projector.bind(None,'pressure',a)
    if mode=='coarse':
        geo=CoarseGuess(a,cfg.cells)
    if mode=='logical':
        logical=logical_inverse(cfg.cells)
    if mode in ('linear','unet') or collect:
        # Charges geometry feature construction, even though the PDE driver
        # would already have a mesh. No geometry is cached between runs.
        mesh,_=warped_mesh(cfg.cells,rec['case']['strength'])
        metrics=metric_channels(mesh,cfg.cells,a)
        if not collect:
            predictor=Inference(mode,out/f'{mode}.pt',metrics)
    setup=perf_counter()-start
    history=[];sols=[];data=[];residuals=[];origins=[]
    active=0;apply_time=0.
    try:
        for i,rhs in enumerate(seq):
            if projector:
                g=projector.predict('p',rhs)
            else:
                g=None if not history else history[-1]
                if len(history)==2:
                    g=2*g-history[-2]
            correct=mode not in ('original','fischer')
            # Unmodified baseline paths pay no extra residual test. Every
            # correction arm computes and pays for its actual input residual.
            if correct or collect:
                r=rhs if g is None else rhs-a@g
                valid=np.linalg.norm(r)>max(cfg.rtol*np.linalg.norm(rhs),1e-13)
                if valid and correct:
                    tic=perf_counter()
                    if mode=='oracle':
                        update=rec['reference'][i] if g is None else rec['reference'][i]-g
                    elif mode=='vcycle':
                        update=solver.preconditioner@r
                    elif mode=='coarse':
                        update=geo.p@geo.coarse.solve(geo.r@r)
                    elif mode=='logical':
                        update=logical@r
                    else:
                        update=predictor(r)
                    g=update if g is None else g+update
                    apply_time+=perf_counter()-tic
                    active+=1
            solution=solver.solve(rhs,initial_guess=g)
            if collect and valid:
                error=solution if g is None else solution-g
                scale=max(float(np.sqrt(r@r/len(r))),1e-30)
                data.append((lift(r/scale,cfg.cells),error/scale))
            if projector:
                projector.observe('p',rhs,solution)
            history=(history+[solution])[-2:];sols.append(solution)
            origins.append(g)
        elapsed=perf_counter()-start
        stats=solver.summary()
    finally:
        solver.close()
    for rhs,g in zip(seq,origins):
        residuals.append(float(np.linalg.norm(rhs if g is None else rhs-a@g)/max(np.linalg.norm(rhs),1e-30)))
    result={'seconds':elapsed,'setup_seconds':setup,'correction_apply_seconds':apply_time,'active_steps':active,
            'iterations':[r['iterations'] for r in solver.records], 'relative_initial_residuals':residuals,'linear':stats}
    if collect:
        # Add random smooth or broadband nodal fields. Their labels exactly
        # solve A p = rhs by construction and contain no analytic flow data.
        rng=np.random.default_rng(85+cfg.cells)
        for i in range(18):
            p=gaussian_filter(rng.normal(size=(cfg.cells+1,cfg.cells+1)),
                              sigma=(0,.6,1.5,3.,cfg.cells/6)[i%5]).ravel()
            p=p[1:]-p[0];r=a@p
            scale=max(float(np.sqrt(r@r/len(r))),1e-30)
            data.append((lift(r/scale,cfg.cells),p/scale))
        group={'metrics':metrics,'matrix':tensor_matrix(a),'loads':torch.cat([v for v,p in data]),
               'targets':torch.tensor(np.stack([p for v,p in data]),dtype=torch.float32)}
        return result,np.stack(sols),group
    return result,np.stack(sols)


def screen(records):
    mode_times=[];iterations=[];apply=[]
    for item in records:
        rs=item['rounds'];wall=np.median(item['walls'])
        times=np.array([np.median([r[m]['seconds'] for r in rs]) for m in METHODS])
        mode_times.append(wall+times-times[0])
        iterations.append([sum(rs[0][m]['iterations']) for m in METHODS])
        apply.append([np.median([r[m]['correction_apply_seconds'] for r in rs]) for m in METHODS])
    walls=np.array(mode_times); best=walls[:,1:6].min(1)
    reduction=lambda ratio:float(1-np.exp(np.log(ratio).mean()))
    return {'projected_full_seconds':mode_times,'pressure_iterations':iterations,'correction_seconds':apply,
            'unet_vs_each':{m:reduction(walls[:,6]/walls[:,i]) for i,m in enumerate(METHODS)},
            'unet_vs_best_conventional':reduction(walls[:,6]/best),
            'observed_perfect_guess_vs_fischer':reduction(walls[:,7]/walls[:,1]),
            'passed':reduction(walls[:,6]/walls[:,1])>=.10 and reduction(walls[:,6]/best)>=.02}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=new_directory(args.output)
    save(out/'design.json',{'fit_cases':FIT,'development_mesh_holdout':VALID,'reserved_full_test':RESERVED,
         'modes':METHODS,'seed':457,'optimizer_steps':STEPS,'backend':versions('pyamg'),
         'gate':'Frozen development full-time projections >=10% vs Fischer and >=2% vs best matched conventional control before evaluating reserved sizes/flow patterns.',
         'architecture':'8-channel recursive Neumann-load U-Net. Three shared 3x3 convolutions, refinement skip at each scale, conservative restriction, bilinear prolongation, pinned output. Comparable fitted linear version omits nonlinear activations. Both optimize original Schur residual plus field error.',
         'training':'Only actual nonconverged pressure corrections from Fischer-recycled solves plus 18 arbitrary solver-consistent fields per training matrix. No analytic manufactured pressure is input or label.',
         'timing':'Three warm full baselines, then one warm-up and four randomized paired replay rounds. Both neural modes load state and prepare metrics per trajectory. PyTorch runtime already imported; all model loading/inference charged. Fine certified AMG(.5)-CG never substituted.'})
    start=perf_counter();groups=[]
    for case in FIT:
        rec=bank(case)
        _,_,group=replay(rec,'fischer',out,collect=True)
        groups.append(group)
    data_s=perf_counter()-start
    train_times={}
    for mode in ('linear','unet'):
        start=perf_counter();train(groups,out/f'{mode}.pt',mode=='unet',STEPS)
        train_times[mode]=perf_counter()-start
    save(out/'frozen.json',{'collection_seconds_including_walls':data_s,'training_seconds':train_times,
             'examples_per_group':[len(g['loads']) for g in groups],
             'sha256':{m:sha256((out/f'{m}.pt').read_bytes()).hexdigest() for m in ('linear','unet')}})
    rng=np.random.default_rng(645);records=[]
    for i,case in enumerate(VALID):
        rec=bank(case);_,rec['reference']=replay(rec,'fischer',out)
        rounds=[]
        for rep in range(5):
            runs={}
            for mode in rng.permutation(METHODS):
                result,sols=replay(rec,mode,out)
                diff=float(abs(sols-rec['reference']).max())
                if not np.isfinite(diff) or diff>1e-5:raise RuntimeError(f'{mode} pressure error {diff}')
                result['max_pressure_difference']=diff
                runs[mode]=result
            if rep: rounds.append(runs)
        row={'case':rec['case'],'walls':rec['walls'],'rounds':rounds}
        save(out/f'development-{i}.json',row);records.append(row)
        print(i,{m:sum(rounds[0][m]['iterations']) for m in METHODS},flush=True)
    result=screen(records)
    result['projected_full_seconds']=np.asarray(result['projected_full_seconds']).tolist()
    save(out/'screen.json',result)
    print(result['unet_vs_each'],result['passed'],flush=True)


if __name__=='__main__':
    main()

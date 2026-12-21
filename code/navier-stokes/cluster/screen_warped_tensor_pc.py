"""Training-only study of the separable logical pressure inverse as a warped-grid PC."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator

from benchmark_selector import VelocitySelector, train
from benchmark_warped_thresholds import save, simulate_case
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions
from ns_amg.warped_mesh import warped_mesh
from ns_amg.warped_transfer import logical_inverse

# Each (intercept, slope) prescribes a positive nodal Jacobi damping on the
# physical Schur row-sum scale; (None, None) leaves the plain logical PC unchanged.
ACTIONS = ('stock', 'logical', (.45,0.), (1.,0.), (1.55,0.), (1.,.70), (1.,-.70), (.45,.75))
CASES = [(n,s, (.025,.18)[(i+j)%2], (1,2)[(i+j)%2],1)
         for i,n in enumerate((22,38,54)) for j,s in enumerate((.12,.48,.84))]
REPEATS=4
SEED=840


def distortion(mesh,n):
    x,y=(p.reshape(n+1,n+1) for p in mesh.p)
    a,b=np.gradient(x,1/n);c,d=np.gradient(y,1/n)
    det=a*d-b*c
    if np.any(det<=0):
        raise ValueError('Nonpositive nodal metric')
    # bounded shear/anisotropy from the singular values of the coordinate map.
    trace=a*a+b*b+c*c+d*d
    ratio=np.sqrt(np.maximum(1-4*(det/trace)**2,0))
    return ratio.ravel()[1:]


def construct(a,mesh,cfg,action):
    if action=='stock':
        return None
    ref=logical_inverse(cfg.cells)
    if action=='logical':
        return ref
    bias,slope=action
    gamma=np.full(a.shape[0],bias) if not slope else bias+slope*distortion(mesh,cfg.cells)
    # Gershgorin gives rho(H A) < 2, ensuring 2H - HAH is SPD. The
    # additional congruence of SPD ref preserves SPD for standard outer PCG.
    if not np.all((gamma>0) & (gamma<2)):
        raise ValueError('Damping must be strictly between zero and two')
    h=gamma/np.asarray(abs(a).sum(axis=1)).ravel()
    def cycle(rhs):
        r=np.asarray(rhs).ravel()
        u=h*r
        rem=r-a@u
        z=ref@rem
        return u+z+h*(rem-a@z)
    return LinearOperator(a.shape,matvec=cycle,rmatvec=cycle,dtype=float)


def replay(rec,j):
    a,cfg,seq=rec['matrix'],rec['cfg'],rec['seq']
    start=perf_counter()
    inverse=construct(a,rec['mesh'],cfg,ACTIONS[j])
    solver=AMGSolver(a,.5,'pyamg',cfg.rtol,preconditioning_matrix=inverse)
    setup=perf_counter()-start
    history=[]
    solutions=[]
    try:
        for r in seq:
            initial=None if not history else history[-1]
            if len(history)==2:
                initial=2*history[-1]-history[-2]
            x=solver.solve(r,initial_guess=initial)
            history=(history+[x])[-2:]
            solutions.append(x)
        seconds=perf_counter()-start
        summary=solver.summary()
    finally:
        solver.close()
    return {'seconds':seconds,'setup_seconds':setup,'summary':summary}, np.stack(solutions)


def collect(case,rng):
    n,s,nu,wx,wy=case
    cfg=Config(cells=n,dt=.0025/n,steps=24,viscosity=nu,warm_start=True,x_waves=wx,y_waves=wy)
    c={'config':asdict(cfg),'strength':s}
    base,_,(a,seq)=simulate_case(c,capture=True)
    mesh,metrics=warped_mesh(n,s)
    info={'cfg':cfg,'mesh':mesh,'matrix':a['pressure'],'seq':seq['pressure']}
    _,reference=replay(info,0)
    walls=[simulate_case(c)[0]['seconds'] for _ in range(3)]
    rounds=[]
    order=rng.permutation(len(ACTIONS))
    for i in range(REPEATS+1):
        runs={}
        for j in (rng.permutation(len(ACTIONS)) if not i else np.roll(order,2*(i-1))):
            j=int(j)
            run,sol=replay(info,j)
            error=float(abs(sol-reference).max())
            if not np.isfinite(error) or error>1e-5:
                raise ValueError(f'Unacceptable pressure disagreement {error} for {ACTIONS[j]}')
            run['max_pressure_difference']=error
            runs[j]=run
        if i:
            rounds.append(runs)
    costs=np.median([[r[j]['seconds'] for j in range(len(ACTIONS))] for r in rounds],axis=0)
    x=[np.log2(n),s,metrics['minimum_singular_bound'],metrics['p90_condition_bound'],np.log2(nu*cfg.dt*n*n)]
    return {'case':c,'rounds':rounds,'baseline_walls':walls,'features':x,'cost_ratio':(costs/costs[1]).tolist(),
            'split':'train','iterations':[rounds[0][j]['summary']['iterations'] for j in range(len(ACTIONS))]}


def rules(rows):
    x=np.array([r['features'] for r in rows]);c=np.array([r['cost_ratio'] for r in rows])
    const=int(c.mean(0).argmin());rule=(0,0.,const,const)
    score=c[:,const].mean()
    for j,z in enumerate(x.T):
        knots=np.unique(z)
        for cut in (knots[:-1]+knots[1:])/2:
            mask=z<=cut
            lo=int(c[mask].mean(0).argmin());hi=int(c[~mask].mean(0).argmin())
            v=np.where(mask,c[:,lo],c[:,hi]).mean()
            if v<score:
                score=v;rule=(j,cut,lo,hi)
    return const,rule


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);args=p.parse_args()
    out=new_directory(args.out)
    save(out/'design.json',{'train':CASES,'actions':ACTIONS,'repeats':REPEATS,'seed':SEED,
         'backend':versions('pyamg'),'train_screen_only':True,
         'projected_time':'Median baseline full-wall plus difference in median entire pressure replay cost (setup, all applies and checks).',
         'validation':'Leave each training mesh size out, three folds. Train an 8-hidden-unit tanh log-cost ANN; compare same-input fitted one-split, nearest-neighbor and fixed choices. No held-out test used.',
         'stop':'Do not advance if best casewise measured action gains <2% over plain logical in estimated full time, or trained ANN gains <2% over strongest fitted control.'})
    rows=[];rng=np.random.default_rng(SEED)
    for i,case in enumerate(CASES):
        rec=collect(case,rng);rows.append(rec);save(out/f'train-{i}.json',rec)
        print('case',i+1,'iterations',rec['iterations'],flush=True)
    picks=[]
    load=[]
    for n in (22,38,54):
        fit=[r for r in rows if r['case']['config']['cells']!=n]
        path=train(fit,out,f'encoder-except-{n}.npz')
        const,(col,cut,low,high)=rules(fit)
        matrix=np.array([r['features'] for r in fit]);scale=matrix.std(0).clip(1e-8)
        costs=np.array([r['cost_ratio'] for r in fit])
        for r in (r for r in rows if r['case']['config']['cells']==n):
            x=np.array(r['features']);tic=perf_counter()
            choice=int(VelocitySelector(path).scores(x.astype('float32')).argmin());load.append(perf_counter()-tic)
            nn=np.argsort(np.sum(((matrix-x)/scale)**2,axis=1),kind='stable')[: min(4,len(fit))]
            picks.append([0,1,const,low if x[col]<=cut else high,int(costs[nn].mean(0).argmin()),choice,
                          int(np.argmin(r['cost_ratio']))])
    costs=np.array([np.median([[rep[j]['seconds'] for j in range(len(ACTIONS))] for rep in r['rounds']],axis=0) for r in rows])
    base=np.array([np.median(r['baseline_walls']) for r in rows])
    wall=base[:,None]+np.take_along_axis(costs,np.array(picks),1)-costs[:,0:1]
    wall[:,5]+=load
    red=lambda v:float(1-np.exp(np.log(v).mean()))
    report={'picks':picks,'methods':['stock','logical','fitted_constant','stump','four_neighbor','ann','casewise_best'],
            'projected_wall_seconds':wall.tolist(),'ann_loading_and_inference':load,
            'logical_vs_stock':red(wall[:,1]/wall[:,0]),'ann_vs_stock':red(wall[:,5]/wall[:,0]),
            'ann_vs_logical':red(wall[:,5]/wall[:,1]),
            'ann_vs_each_fitted':[red(wall[:,5]/wall[:,j]) for j in (2,3,4)],
            'best_any_vs_logical':red(wall[:,-1]/wall[:,1]),
            # Optimistically remove the entire tuned pressure subsystem.
            'zero_pressure_work_vs_logical':red((base-costs[:,0])/wall[:,1]),
            'iterations_by_action':np.sum([r['iterations'] for r in rows],axis=0).tolist(),
            'max_pressure_difference':max(x['max_pressure_difference'] for r in rows for rep in r['rounds'] for x in rep.values())}
    save(out/'screen.json',report)
    print({k:v for k,v in report.items() if '_vs_' in k},flush=True)


if __name__=='__main__':
    main()

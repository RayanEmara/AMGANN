"""Conditional L4 hybrid study with CPU exact pressure and GPU BoomerAMG velocity."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from benchmark_graded import settings
from benchmark_hierarchy import ACTIONS, checkpoint
from benchmark_hierarchy_followup import HASHES, choice, freeze, sha, validate_fields
from benchmark_sampled_hierarchy import CORRECTION_SHA256
from benchmark_selector import VelocitySelector
from ns_amg import velocity_polynomial
from ns_amg.direct_pressure import TensorPressureSolver
from ns_amg.fem import Config, simulate
from ns_amg.linear import BoomerChoice, SolverChoice
from ns_amg.pipeline import new_directory, versions
from ns_amg.velocity_polynomial import VelocityPolynomial

ARMS = ('fixed','tensor','sampled_fixed','sampled_constant','sampled_rule','sampled_knn','sampled_ann','polynomial_ann')
HIERARCHY = {'sampled_constant':'constant','sampled_rule':'rule','sampled_knn':'knn','sampled_ann':'ann'}
MATCHED = ('sampled_fixed','sampled_constant','sampled_rule','sampled_knn')
POLY_HASHES = {'design.json':'649b73943a105aa1a410a8a70804ca8d4ec9e25eb6c62962f8a94957b6b336c8',
               'polynomial.npz':'dfd4256ea841dbca3a150765f0f66db3ee52096c428bd9a834ba34c894792722'}
SEED = 61319


def protocol(smoke):
    cases=[]
    for i,n in enumerate((7,10) if smoke else (100,156)):
        for j,g in enumerate((0.,1.,2.)):
            odd=(i+j)%2
            cfg=replace(settings(n,g,(.035,.14)[odd],3 if smoke else 24),x_waves=1+odd,y_waves=1)
            cases.append(asdict(cfg))
    return {'cases':[cases[i] for i in np.random.default_rng(SEED).permutation(6)],'arms':list(ARMS),
            'rounds':8,'initial_seed':SEED,'confirmation_seed':SEED+1,'backend':'pyamg' if smoke else 'petsc-cuda',
            'cpu_smoke':smoke,'hierarchy_job':'38392','hierarchy_hashes':HASHES,
            'polynomial_job':'38365','polynomial_hashes':POLY_HASHES,'velocity_implementation_sha256':CORRECTION_SHA256,
            'source_of_pressure_gain':'Direct CPU tensor solves for the original pinned Schur on separable rectangles; no pressure AMG is built for hybrid arms.',
            'velocity':'Original full PETSc CUspARSE + hypre/GPU velocity solves. Sampled and polynomial corrections run on CPU. '
                       'The CPU smoke maps GPU hierarchy actions to their scalar thresholds and tests orchestration only.',
            'timing':'One complete readiness per arm/case, eight Williams rounds. Measure full simulation including configuration/model load, '
                     'features/inference, all CPU assembly, pressure setup and certification, GPU setup, host/device transfers, and field diagnostics.',
            'estimand':'Equal-case geometric mean of ratios of eight-run full wall medians. Report practical hybrid improvement vs stock; '
                       'hierarchy NN vs all four same-correction controls; velocity polynomial ANN vs sampled fixed (matched hierarchy) and tensor-only.',
            'criterion':'Hierarchy ANN: >=10% lower time vs original warm .5, distinct actions vs every matched control, positive lower '
                        '5% paired bootstrap savings vs strongest matched control. Polynomial ANN: >=10% lower vs stock, lower vs tensor-only, '
                        'and positive lower 5% paired bootstrap savings against sampled-fixed and every prespecified conventional hybrid arm. '
                        'Repeat in independent GPU allocation for confirmation.'}


def load_policy(out,selector):
    if selector=='ann':
        return VelocitySelector(out/'model.npz')
    if selector=='knn':
        with np.load(out/'knn.npz',allow_pickle=False) as f:
            return {k:f[k] for k in f if k.startswith('velocity_')}
    return None


def choices_for(design, out, controls):
    picks=[]
    for raw in design['cases']:
        cfg=Config(**raw)
        picks.append({arm:choice(selector,cfg,'velocity',controls,load_policy(out,selector))
                      for arm,selector in HIERARCHY.items()})
    return picks


def measure(cfg,arm,out,controls,backend):
    start=perf_counter()
    selector=HIERARCHY.get(arm,'fixed')
    model=load_policy(out,selector)
    poly_mode='sampled' if arm.startswith('sampled_') else ('ann' if arm=='polynomial_ann' else None)
    poly=VelocityPolynomial(poly_mode,out/'polynomial.npz') if poly_mode else None
    load_seconds=perf_counter()-start if model is not None or poly_mode=='ann' else 0.
    index=0
    def select(matrix,role,horizon):
        nonlocal index
        if role!='velocity':
            raise ValueError('Hybrid selector should only see the velocity operator')
        index=choice(selector,cfg,role,controls,model)
        action=ACTIONS[index]
        return action.theta if backend=='pyamg' and isinstance(action,SolverChoice) else action
    report,fields,_=simulate(cfg,backend,select if selector!='fixed' else None,structured=True,
        guess_policy=poly,preconditioner_factory=poly.bind if poly else None,
        direct_pressure_factory=None if arm=='fixed' else TensorPressureSolver)
    seconds=perf_counter()-start
    v,p=report['linear']['velocity'],report['linear']['pressure']
    a=ACTIONS[index]
    theta=a.theta if isinstance(a,SolverChoice) else a
    if (not np.isfinite(seconds) or seconds<=0 or v['solves']!=2*cfg.steps or p['solves']!=cfg.steps+1
            or v['theta']!=theta or not np.isfinite(v['max_relative_residual'])):
        raise ValueError('Invalid full-simulation timing, solver count or velocity action')
    for op in ([v,p] if arm=='fixed' else [v]):
        if backend=='petsc-cuda' and (op['preconditioner'],op['matrix_type'],op['vector_type'])!=('hypre','seqaijcusparse','seqcuda'):
            raise ValueError('GPU velocity and reference pressure require cuSPARSE, CUDA vectors and hypre')
    if backend=='petsc-cuda' and v.get('hierarchy_options')!=(a.options() if isinstance(a,BoomerChoice) else None):
        raise ValueError('Applied velocity hierarchy differs from frozen selection')
    if arm=='fixed':
        if p['theta']!=.5 or not np.isfinite(p['max_relative_residual']):
            raise ValueError('Stock warm pressure baseline changed')
    elif (p['method']!='direct-tensor' or p['execution']!='host-cpu' or p['preconditioner'] is not None
            or p['iterations']!=0 or p['direct_applications']<p['solves'] or not 0<=p['max_tolerance_ratio']<=1):
        raise ValueError('Hybrid pressure must be a certified CPU direct solve')
    if len(report['diagnostics'])!=cfg.steps or any(not np.isfinite(list(d.values())).all()
                        or d['weak_divergence']>1e-8 for d in report['diagnostics']):
        raise ValueError('Invalid time-step diagnostic')
    return {'seconds':seconds,'load_seconds':load_seconds,'velocity_action_index':index,
            'velocity_correction':poly_mode,'velocity_execution':backend,
            'pressure_execution':backend if arm=='fixed' else 'host-cpu-direct-tensor',
            'selection_seconds':report['selection_seconds'],'assembly_seconds':report['assembly_seconds'],
            'linear':report['linear'],'diagnostics':report['diagnostics']}, {k:fields[k] for k in ('u','v','p')}


def paired(cfg,order,out,controls,backend):
    runs,fields={},{}
    for arm in order:
        runs[arm],fields[arm]=measure(cfg,arm,out,controls,backend)
    validate_fields(runs,fields)
    for arm,r in runs.items():
        for d,b in zip(r['diagnostics'],runs['fixed']['diagnostics']):
            for key in ('velocity_l2_error','pressure_l2_error','kinetic_energy','divergence_l2'):
                if abs(d[key]-b[key])>1e-5:
                    raise ValueError(f'{arm}: change in physical diagnostic {key}')
    return {'order':order,'runs':runs}


def summarize(cases,allocation,smoke):
    times=np.array([[[r['runs'][a]['seconds'] for a in ARMS] for r in c['rounds']] for c in cases])
    med=np.median(times,axis=1)
    actions=np.array([[c['rounds'][0]['runs'][a]['velocity_action_index'] for a in ARMS] for c in cases])
    for i,c in enumerate(cases):
        if any([r['runs'][a]['velocity_action_index'] for a in ARMS]!=actions[i].tolist() for r in c['rounds']):
            raise ValueError('Frozen action changed between timing rounds')
    ratios=np.exp(np.log(med[:,:,None]/med[:,None,:]).mean(axis=0))
    matched=[ARMS.index(a) for a in MATCHED]
    rng=np.random.default_rng(48309)
    i=rng.integers(len(cases),size=(3000,len(cases),1))
    j=rng.integers(8,size=(3000,len(cases),8))
    boot=np.median(times[i,j],axis=2)
    def compare(arm,controls):
        k=ARMS.index(arm)
        distinct={ARMS[l]:int(np.sum(actions[:,k]!=actions[:,l])) for l in controls}
        # Bootstrap each paired round and each case once for all arms.
        best=np.exp(np.log(boot[:,:,k,None]/boot[:,:,controls]).mean(axis=1)).max(axis=1)
        lower=float(np.quantile(1-best,.05))
        return {'ann_over_controls':{ARMS[l]:float(ratios[k,l]) for l in controls},
                'cases_with_different_hierarchy':distinct,'lower_5_savings_vs_best_control':lower,
                'criterion_met':None if smoke else bool(ratios[k,0]<=.90 and lower>0
                        and (all(v>0 for v in distinct.values()) if arm=='sampled_ann' else ratios[k,1]<1))}
    return {'allocation':allocation,'cpu_smoke':smoke,'arms':list(ARMS),
            'cases':[{'config':c['config'],'median_seconds':dict(zip(ARMS,med[i])),
                      'velocity_action_indices':dict(zip(ARMS,map(int,actions[i]))),
                      'paired_wins':{a:{b:int((times[i,:,ARMS.index(a)]<times[i,:,ARMS.index(b)]).sum())
                                       for b in ARMS if b!=a} for a in ('sampled_ann','polynomial_ann')}}
                     for i,c in enumerate(cases)],
            'geomean_time_over_stock':dict(zip(ARMS,ratios[:,0])),
            'geomean_time_over_tensor_warm':dict(zip(ARMS,ratios[:,1])),
            'hierarchy_attribution':compare('sampled_ann',matched),
            'polynomial_attribution':compare('polynomial_ann',[1,*matched])}


def run(source,poly_source,output,smoke=False,confirm=None):
    allocation=os.environ.get('NS_ALLOCATION','local')
    if not smoke and allocation=='local':
        raise ValueError('GPU comparison requires a cluster allocation')
    design=protocol(smoke)
    if sha(Path(velocity_polynomial.__file__))!=CORRECTION_SHA256:
        raise ValueError('Sampled/ANN velocity correction source changed')
    for name,digest in POLY_HASHES.items():
        if sha(poly_source/name)!=digest:
            raise ValueError(f'Frozen 38365 {name} mismatch')
    out=new_directory(output)
    controls=freeze(source,out)
    shutil.copyfile(poly_source/'polynomial.npz',out/'polynomial.npz')
    seed=SEED+int(confirm is not None)
    predicted=choices_for(design,out,controls)
    # Fixed artifact comparisons only. No benchmark timings enter this report.
    runinfo={'allocation':allocation,'seed':seed,'hierarchy_input_hashes':HASHES,
             'polynomial_input_hashes':POLY_HASHES,'neighbor_sha256':sha(out/'knn.npz'),
             'velocity_actions_before_timing':predicted,'versions':versions(design['backend']),
             'host_cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
             'thread_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
             'deadline_epoch':os.environ.get('NS_STOP_EPOCH') or None}
    if confirm is not None:
        old=json.loads((confirm/'summary.json').read_text())
        prior=json.loads((confirm/'run.json').read_text())
        same_prior=(json.loads((confirm/'design.json').read_text())==design
                  and old['allocation']!=allocation and prior['allocation']==old['allocation']
                  and prior['seed']==SEED and len(old['cases'])==len(design['cases'])
                  and prior['velocity_actions_before_timing']==predicted
                  and prior['neighbor_sha256']==runinfo['neighbor_sha256'])
        if not same_prior or out.resolve().is_relative_to(confirm.resolve()):
            raise ValueError('Confirmation requires the same frozen choices and a completed independent original allocation')
        runinfo['confirmed_allocation']=old['allocation']
    checkpoint(out/'design.json',design)
    checkpoint(out/'run.json',runinfo)
    packets=[]
    for i,raw in enumerate(design['cases']):
        cfg=Config(**raw)
        rng=np.random.default_rng([seed,i]);perm=rng.permutation(ARMS)
        orders=[perm[(np.array([0,1,7,2,6,3,5,4])+offset)%8].tolist() for offset in rng.permutation(8)]
        packet={'allocation':allocation,'config':raw,'orders':orders,
                'readiness':paired(cfg,list(ARMS),out,controls,design['backend']),'rounds':[]}
        path=out/f'case-{i}-{cfg.cells}-g{cfg.wall_grading:g}.json'
        checkpoint(path,packet)
        for j,order in enumerate(orders):
            packet['rounds'].append(paired(cfg,order,out,controls,design['backend']))
            checkpoint(path,packet)
            print('case',i+1,'of',len(design['cases']),'round',j+1,'of',len(orders),flush=True)
        packets.append(packet)
    checkpoint(out/'summary.json',summarize(packets,allocation,smoke))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('poly_source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--cpu-smoke',action='store_true')
    p.add_argument('--confirm',type=Path)
    a=p.parse_args()
    run(a.source,a.poly_source,a.output,a.cpu_smoke,a.confirm)

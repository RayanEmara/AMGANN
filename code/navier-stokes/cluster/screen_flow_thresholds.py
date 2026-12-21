"""Can prescribed flow frequencies improve original scalar AMG-threshold choices?"""
import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_large_device import checkpoint, read_checkpoint, sha
from benchmark_selector import VelocitySelector, train
from ns_amg.fem import Config, exact, forcing, simulate
from ns_amg.pipeline import new_directory, versions


GRID = (.025, .1, .3, .5, .7)
ACTIONS = tuple(product(GRID, repeat=2))
BASE = ACTIONS.index((.5,.5))
SIZES = (32, 56, 80)
WAVES = ((1,1),(4,1),(1,4),(3,3))
MODES = ("fixed","constant","rule","nearest","operator_ann","flow_ann")
SEED = 58321


def cases(sizes, viscosities, waves):
    return [Config(cells=n, viscosity=nu, x_waves=k, y_waves=l, dt=.0002, steps=12,
                   warm_start=True, rtol=1e-9) for n,nu,(k,l) in product(sizes,viscosities,waves)]


def design():
    return {
        "training": [asdict(c) for c in cases(SIZES,(.025,.25),WAVES)],
        "reserved": [asdict(c) for c in cases((46,74),(.065,),((2,1),(1,3),(3,2),(4,4)))],
        "actions": ACTIONS, "seed": SEED, "modes": MODES,
        "labels": "Full structured Q2/Q1 PyAMG simulations, identical explicit convection, warm velocity and pressure extrapolants and rtol=1e-9. At each of 24 training cases run all 25 scalar threshold pairs, with a separate full warmup per candidate, and two independently randomized forward/reverse order pairs. Keep all four raw timings. Compare final fields and diagnostics against ordinary warm .5.",
        "inputs": "Before assembly, two features from mesh/operator metadata: log2(cells), log2(nu dt cells^2). Optional known forcing wave counts: log2(kx), log2(ky). No fields, analytic solution, timings, or future RHS observations are supplied to the predictors. The velocity and pressure hierarchy settings are selected together once per complete simulation.",
        "model": "Existing 8-tanh-hidden, 25-log-cost-output MLP, original training seed 7 and 300 iterations. Fit one operator-only and one flow-aware MLP. Controls: globally optimal constant threshold pair, one-split cost-minimizing rule and standardized inverse-square-distance four-neighbor numerical interpolant using the same flow metadata. Each model sees identical training cases, wall labels and actions.",
        "validation": "Withhold every case on one entire training mesh at a time. Score model selections on independent recorded full-simulation surfaces then measure all six frozen predictors in fresh end-to-end training-size runs, including model file reads, features and decisions. Per case, one readiness round and six paired Williams rounds; compare all fields. Reselect all data-derived controls per fold. Repeat-out oracle selects full threshold pair from opposite forward/reverse pair and is scored in held-out pair; compare pooling same operator vs separate flows to isolate flow information.",
        "gate": "Open reserved sizes only if repeat-out per-flow oracle and fresh cross-fit flow ANN both <=0.90 times fixed .5 by equal-case geometric wall ratio; flow ANN must beat every same-data control plus the operator-only ANN and have positive fifth-percentile paired case/round bootstrap gain vs strongest comparator. Otherwise stop at training. Reserve whole sizes 46,74, unseen viscosity .065 and wave tuples.",
        "physics": "Independent finite-difference residual check for each prescribed forcing. Numerical max CFL <.5, identical physical horizon, at least eight pressure cells per fastest prescribed velocity period. Report both fixed-dt spatial refinement and simultaneous h,dt refinement; both velocity and pressure L2 errors must decrease under joint refinement. Before any threshold timing, an initial fixed-dt check found a pressure time-splitting floor on (1,1); this prompted the joint-refinement check, without changing any flow cases, actions, controls or timing gates.",
        "versions":versions("pyamg"),
    }


def inputs(c, use_flow):
    x = [np.log2(c.cells), np.log2(c.viscosity*c.dt*c.cells**2)]
    if use_flow:
        x.extend((np.log2(c.x_waves), np.log2(c.y_waves)))
    return np.asarray(x, dtype=np.float32)


def forcing_error(c):
    xyz = np.array([[.173,.278,.639,.747],[.391,.723,.213,.537]])
    def field(x,t):
        return np.asarray(exact(x,t,c.x_waves,c.y_waves))
    h, t = 1e-5, .0016
    s = field(xyz,t)
    time_der = (field(xyz,t+h) - field(xyz,t-h))/(2*h)
    calc = time_der[:2].copy()
    lap = np.zeros_like(calc)
    for axis in range(2):
        delta=np.zeros((2,1)); delta[axis]=h
        fplus,fminus=field(xyz+delta,t),field(xyz-delta,t)
        der=(fplus-fminus)/(2*h)
        calc += s[axis]*der[:2]
        calc[axis] += der[2]
        lap += (fplus[:2] - 2*s[:2] + fminus[:2])/h**2
    calc -= c.viscosity*lap
    target = np.asarray(forcing(xyz,t,c.viscosity,c.x_waves,c.y_waves))
    return float(np.max(np.abs(calc-target))/max(1.,np.max(np.abs(target))))


def physics(d,out):
    checks=[]
    for c in (Config(**raw) for raw in d["training"] if raw["cells"]==min(SIZES)):
        fd=forcing_error(c)
        if fd>2e-6:
            raise ValueError(f"Manufactured forcing failed finite-difference check: {fd}")
        diagnostics=[]
        fine = replace(c,cells=2*c.cells)
        for trial in (c, fine, replace(fine,dt=c.dt/2,steps=2*c.steps)):
            r,_,_=simulate(trial,"pyamg",structured=True)
            diagnostics.append(r["diagnostics"][-1])
        if any(diagnostics[2][k]>=diagnostics[0][k] for k in ("velocity_l2_error","pressure_l2_error")):
            raise ValueError(f"Refinement failed at {c}: {diagnostics}")
        checks.append({"config":asdict(c),"forcing_relative_error":fd,
                       "refinement_final":dict(zip(("coarse","fine_fixed_dt","fine_half_dt"),diagnostics))})
    for raw in d["training"]+d["reserved"]:
        c=Config(**raw)
        if c.cells / max(c.x_waves,c.y_waves) < 8 or 4*np.pi*c.cells*c.dt>=.5:
            raise ValueError("Unresolved flow or unsafe manufactured-field CFL bound")
    checkpoint(out/"physics.json",{"checks":checks})


def threshold_selector(pair):
    return lambda matrix, role, horizon: pair[0 if role=="velocity" else 1]


def trajectory(c, selector):
    r, fields, _ = simulate(c, "pyamg", selector, structured=True)
    diag=r["diagnostics"]
    m={role:o["theta"] for role,o in r["linear"].items()}
    if any(a not in GRID for a in m.values()) or max(v["weak_divergence"] for v in diag)>1e-8:
        raise ValueError("AMG or divergence check failed")
    return {"pair":[m["velocity"],m["pressure"]], "linear":r["linear"],
            "max_cfl":max(s["cfl"] for s in diag),"final":diag[-1]}, {k:fields[k] for k in ("u","v","p")}


def verify(record, fields, reference):
    ref, exact_fields=reference
    diff={k:float(np.max(np.abs(v-exact_fields[k]))) for k,v in fields.items()}
    if not np.isfinite(list(diff.values())).all() or max(diff["u"],diff["v"])>1e-6 or diff["p"]>1e-5:
        raise ValueError(f"Thresholds changed final fields: {diff}")
    if any(abs(record["final"][k]-ref["final"][k])>1e-5 for k in ("velocity_l2_error","pressure_l2_error","kinetic_energy","divergence_l2")):
        raise ValueError("Trajectory diagnostics disagree")
    record["field_differences"]=diff


def run_pair(c,a):
    start=perf_counter()
    record,fields=trajectory(c,None if a==BASE else threshold_selector(ACTIONS[a]))
    record["seconds"]=perf_counter()-start
    if tuple(record["pair"])!=ACTIONS[a]:
        raise ValueError("Selected thresholds disagree with label")
    return record,fields


def collect(c,index,path):
    rng=np.random.default_rng([SEED,index])
    reference=run_pair(c,BASE)
    orders=[rng.permutation(len(ACTIONS))]
    for _ in range(2):
        order=rng.permutation(len(ACTIONS))
        orders.extend((order,order[::-1]))
    row={"config":asdict(c),"rounds":[]}
    for b,order in enumerate(orders):
        runs=[]
        for a in order:
            r,fields=run_pair(c,a)
            verify(r,fields,reference)
            if b:
                runs.append({"action":int(a),**r})
        if b:
            row["rounds"].append(runs)
            checkpoint(path,row)
    return row


def costs(record):
    z=np.empty((4,len(ACTIONS)))
    for i,block in enumerate(record["rounds"]):
        if sorted(r["action"] for r in block)!=list(range(len(ACTIONS))):
            raise ValueError("Action block incomplete")
        for r in block:
            z[i,r["action"]]=r["seconds"]
    return z


def rule_fit(x,cost):
    constant=int(cost.mean(0).argmin())
    best=float(cost[:,constant].sum())
    rule=(0,0.,constant,constant)
    for j in range(x.shape[1]):
        z=np.unique(x[:,j])
        for cut in .5*(z[1:]+z[:-1]):
            left=x[:,j]<=cut
            lo,hi=(int(cost[mask].sum(0).argmin()) for mask in (left,~left))
            loss=cost[left,lo].sum()+cost[~left,hi].sum()
            if loss<best:
                best,rule=loss,(j,float(cut),lo,hi)
    return rule


def fit(records,folder):
    folder.mkdir()
    configs=[Config(**r["config"]) for r in records]
    wall=np.stack([costs(r) for r in records])
    y=np.median(wall/wall[:,:,BASE,None],axis=1)
    x=np.stack([inputs(c,True) for c in configs])
    for mode,flow in (("flow_ann",True),("operator_ann",False)):
        rows=[{"split":"train","features":inputs(c,flow).tolist(),"cost_ratio":v.tolist()} for c,v in zip(configs,y)]
        train(rows,folder,mode+".npz")
    np.savez(folder/"nearest.npz",x=x,y=y,scale=x.std(0).clip(.01))
    j,cut,lo,hi=rule_fit(x,y)
    checkpoint(folder/"rule.json",{"j":j,"cut":cut,"lo":lo,"hi":hi})
    checkpoint(folder/"constant.json",{"action":int(y.mean(0).argmin())})
    return {p.name:sha(p) for p in folder.iterdir()}


def decide(c,mode,folder):
    if mode=="fixed":
        return BASE,0.,0.
    start=perf_counter()
    x=inputs(c,mode!="operator_ann") if mode!="constant" else None
    features_seconds=perf_counter()-start
    start=perf_counter()
    if mode.endswith("ann"):
        a=int(VelocitySelector(folder/(mode+".npz")).scores(x).argmin())
    elif mode=="nearest":
        with np.load(folder/"nearest.npz",allow_pickle=False) as f:
            distance=np.sum(((f["x"]-x)/f["scale"])**2,axis=1)
            ids=np.argsort(distance,kind="stable")[:4]
            a=int(np.average(f["y"][ids],axis=0,weights=1/np.maximum(distance[ids],1e-8)).argmin())
    elif mode=="rule":
        rule=read_checkpoint(folder/"rule.json")
        a=rule["lo"] if x[rule["j"]]<=rule["cut"] else rule["hi"]
    elif mode=="constant":
        a=read_checkpoint(folder/"constant.json")["action"]
    else:
        raise ValueError(mode)
    return a,features_seconds,perf_counter()-start


def repeat_oracle(records):
    configs=[Config(**r["config"]) for r in records]
    raw=np.stack([costs(r).reshape(2,2,-1).mean(1) for r in records])
    cases=[]
    for i,c in enumerate(configs):
        same=np.array([(d.cells,d.viscosity)==(c.cells,c.viscosity) for d in configs])
        met={m:[] for m in ("fixed","per_flow","per_operator","optimistic")}
        choices={m:[] for m in met}
        for b in range(2):
            other=1-b
            z=raw[:,other]/raw[:,other,BASE,None]
            aa={"fixed":BASE,"per_flow":int(z[i].argmin()),"per_operator":int(z[same].mean(0).argmin()),
                "optimistic":int(raw[i,b].argmin())}
            for m,a in aa.items():
                met[m].append(float(raw[i,b,a]))
                choices[m].append(ACTIONS[a])
        cases.append({"config":asdict(c),"time":{m:float(np.mean(v)) for m,v in met.items()},"pairs":choices})
    return {"wall_ratio":{m:float(np.exp(np.mean([np.log(r["time"][m]/r["time"]["fixed"]) for r in cases])))
                for m in cases[0]["time"]},"cases":cases}


def group(c, modes, folder):
    measured={}
    fields={}
    for m in modes:
        start=perf_counter()
        a,features_seconds,decision_seconds=decide(c,m,folder)
        r,f=trajectory(c,None if m=="fixed" else threshold_selector(ACTIONS[a]))
        r["seconds"]=perf_counter()-start
        r["feature_seconds"],r["load_and_decision_seconds"]=features_seconds,decision_seconds
        measured[m],fields[m]=r,f
    reference=measured["fixed"],fields["fixed"]
    for m in modes:
        verify(measured[m],fields[m],reference)
    return {"order":modes,"runs":measured}


def paired(c,folder,index,path,seed):
    rng=np.random.default_rng([seed,index])
    perm=rng.permutation(MODES)
    case={"config":asdict(c),"readiness":group(c,list(MODES),folder),"rounds":[]}
    for off in rng.permutation(6):
        order=perm[(np.array([0,1,5,2,4,3])+off)%6].tolist()
        case["rounds"].append(group(c,order,folder))
        checkpoint(path,case)
    return case


def assess(results):
    raw=np.array([[[b["runs"][m]["seconds"] for m in MODES] for b in r["rounds"]] for r in results])
    med=np.median(raw,axis=1)
    rel=np.exp(np.log(med/med[:,0,None]).mean(0))
    rng=np.random.default_rng(90515)
    groups={}
    for i,r in enumerate(results):
        groups.setdefault(r["config"]["cells"],[]).append(i)
    ids=np.concatenate([rng.choice(v,size=(3000,len(v)),replace=True) for v in groups.values()],axis=1)[:,:,None]
    blocks=rng.integers(6,size=(len(ids),len(results),6))
    bs=np.median(raw[ids,blocks],axis=2)
    gain=1-np.max(np.exp(np.log(bs[:,:,-1,None]/bs[:,:,:-1]).mean(1)),axis=1)
    selections=[{m:r["rounds"][0]["runs"][m]["pair"] for m in MODES} for r in results]
    return {"wall_ratio_to_fixed":dict(zip(MODES,rel.tolist())),"paired_lower5_gain_vs_strongest":float(np.quantile(gain,.05)),
            "cases":[{"config":r["config"],"wall_median":dict(zip(MODES,w.tolist())),"choices":s}
                     for r,w,s in zip(results,med,selections)],
            "mean_selection_ms":{m:{k:float(1000*np.mean([b["runs"][m][k] for r in results for b in r["rounds"]]))
                                   for k in ("feature_seconds","load_and_decision_seconds")} for m in MODES}}


def main(out):
    out=new_directory(out)
    d=design(); checkpoint(out/"design.json",d)
    physics(d,out)
    print("Forcing, refinement and CFL checks passed",flush=True)
    rng=np.random.default_rng(SEED)
    records=[None]*len(d["training"])
    for j,i in enumerate(rng.permutation(len(records)),start=1):
        c=Config(**d["training"][i])
        records[i]=collect(c,int(i),out/f"label-{i:02d}.json")
        print("training labels",j,"/",len(records),c.cells,c.viscosity,c.x_waves,c.y_waves,flush=True)
    oracle=repeat_oracle(records);checkpoint(out/"oracle.json",oracle)
    print("Repeat-out oracle",oracle["wall_ratio"],flush=True)
    hashes={}
    for n in SIZES:
        hashes[str(n)]=fit([r for r in records if r["config"]["cells"]!=n],out/f"excluding-{n}")
    hashes["all"]=fit(records,out/"all-training")
    checkpoint(out/"frozen.json",hashes)
    results=[None]*len(records)
    for j,i in enumerate(rng.permutation(len(records)),start=1):
        c=Config(**records[i]["config"])
        results[i]=paired(c,out/f"excluding-{c.cells}",int(i),out/f"crossfit-{i:02d}.json",SEED+1)
        print("crossfit measured",j,"/",len(records),flush=True)
    score=assess(results)
    ratio=score["wall_ratio_to_fixed"]
    passed=(oracle["wall_ratio"]["per_flow"]<=.9 and ratio["flow_ann"]<=.9
            and ratio["flow_ann"]<min(ratio[m] for m in MODES[:-1]) and score["paired_lower5_gain_vs_strongest"]>0)
    checkpoint(out/"crossfit.json",{**score,"passed":bool(passed)})
    print("Full training-only CV",ratio,"advance",passed,flush=True)
    if passed:
        reserved=[paired(Config(**raw),out/"all-training",i,out/f"reserved-{i:02d}.json",SEED+2) for i,raw in enumerate(d["reserved"])]
        checkpoint(out/"reserved.json",assess(reserved))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)

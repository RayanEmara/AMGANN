"""Training-only screen for a prescribed-lid-conditioned velocity warm start."""
import argparse
from collections import deque
from dataclasses import asdict
from math import comb
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from benchmark_large_device import checkpoint, sha
from ns_amg import lid_cavity
from ns_amg.direct_pressure import TensorPressureSolver
from ns_amg.fem import Config
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions
from ns_amg.temporal import polynomial_weights


SIZES=(20,32,44)
MODES=("original","warm","quadratic","cubic","lid","lid_scaled","linear_model","ann","sampled","full_history")
SEED=643990
DEPTH=5


def cases(sizes, viscosities, ramp_steps):
    return [(Config(cells=n, viscosity=nu, dt=.002, steps=32, rtol=1e-9, warm_start=True),k*.002)
            for n in sizes for nu in viscosities for k in ramp_steps]


def metadata(case):
    c,ramp=case
    return {"config":asdict(c),"ramp":ramp}


def protocol():
    return {
        "training":[metadata(c) for c in cases(SIZES,(.015,.10),(5,18))],
        "reserved":[metadata(c) for c in cases((26,38),(.04,.07),(9,23))],
        "arms":MODES,"seed":SEED,"backend":versions("pyamg"),
        "physics":"Original unforced Q2/Q1 cavity, prescribed C2 quartic wall lift, explicit convection, warm velocity CG with PyAMG theta=.5 and unmodified residual tolerances. Original arm uses ordinary .5 for pressure. Every other arm shares the same verified standalone direct tensor pressure solution and original full pinned/unpinned pressure, no-slip, divergence and CFL checks.",
        "policy":"At most five previous converged velocities, separately for u and v. Five candidates: linear, quadratic, cubic, cubic corrected to reproduce the prescribed lid movement, and quadratic extrapolation of the velocity divided by prescribed lid height. Features known before each step: resolution, diffusion number, ramp duration, time/phase, current lid amplitude and its first two discrete differences, history depth, velocity component. Fit MLP or equally informed linear softmax blending coefficients using actual full velocity operator residuals; no analytic target or future field. An independent 256-row minimum-residual predictor sees the current RHS and prior causal RHSs on matching indices.",
        "fit":"Five-way softmax gate, width 10 tanh MLP versus multinomial linear model; fixed seed, normalized input, residual log-energy objective and L2=1e-4. Exclude entire mesh size from either training fit; retain all-training coefficients separately.",
        "headroom":"Zero-cost unrestricted full-domain minimum residual over the five solved histories gives an optimistic algebraic reference. Time both distinct deterministic lid rules, sampled projection and a matched full-domain projection. Fresh time measurements of cross-fit policies include loading, schedule construction, predictor, pressure/velocity setup, both components, checks and physical diagnostics. One warm-up plus ten Williams rounds all arms all training cases. Open reserved cases only if ANN reduces geometric whole time by at least 10% vs direct-pressure warm and beats every comparator, with positive paired bootstrap lower 5% gain versus its strongest competitor. Otherwise stop. All comparisons with original AMG pressure are reported separately.",
    }


def coefficients(step,ramp_steps):
    count=min(step-1,DEPTH)
    if count==0:
        return np.zeros((5,0))
    lin,quad,cubic=(polynomial_weights(count,d) for d in (1,2,3))
    old_amp=lid_cavity.lid_amplitude(step-1-np.arange(count),ramp_steps)
    amp=lid_cavity.lid_amplitude(step,ramp_steps)
    # A signed finite difference annihilates polynomials up through degree
    # count-2. An adjustment along it enforces the known moving-wall value.
    null=np.array([(-1)**i*comb(count-1,i) for i in range(count)],dtype=float)
    null/=np.linalg.norm(null)
    response=old_amp@null
    tuned=cubic.copy()
    if abs(response)>1e-8:
        delta=(amp-old_amp@cubic)/response
        tuned+=np.clip(delta,-32,32)*null
    scaled=quad*amp/np.maximum(old_amp,1e-8)
    diff=scaled-quad
    scaled=quad+diff*min(1.,32/max(np.linalg.norm(diff),1e-30))
    return np.stack((lin,quad,cubic,tuned,scaled))


def features(c,ramp,step,component):
    duration=ramp/c.dt
    am=lid_cavity.lid_amplitude(np.maximum(0,step-np.arange(3)),duration)
    return np.array([np.log2(c.cells),np.log2(c.viscosity*c.dt*c.cells**2),np.log2(duration),
                     np.log2(step),min(step/duration,3),am[0],am[0]-am[1],am[0]-2*am[1]+am[2],
                     min(step-1,DEPTH),component])


class Gates:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as f:
            self.weights=dict(f)

    def __call__(self,x):
        w=self.weights
        x=(x-w["mean"])/w["scale"]
        if "w2" in w:
            return softmax(np.tanh(x@w["w1"]+w["b1"])@w["w2"]+w["b2"],axis=-1)
        return softmax(x@w["w1"]+w["b1"],axis=-1)


def fit(examples,path,hidden):
    x=np.stack([r["x"] for r in examples]); grams=np.stack([r["gram"] for r in examples])
    mean=x.mean(0);scale=x.std(0).clip(1e-5);x=(x-mean)/scale
    rng=np.random.default_rng(743)
    if hidden:
        keys=("w1","b1","w2","b2")
        arrays=[rng.normal(0,.15,(x.shape[1],10)),np.zeros(10),rng.normal(0,.05,(10,5)),np.zeros(5)]
    else:
        keys=("w1","b1");arrays=[np.zeros((x.shape[1],5)),np.zeros(5)]
    ends=np.cumsum([a.size for a in arrays[:-1]])
    def unpack(flat):
        return [v.reshape(a.shape) for v,a in zip(np.split(flat,ends),arrays)]
    def objective(flat):
        w=unpack(flat)
        if hidden:
            h=np.tanh(x@w[0]+w[1]); logits=h@w[2]+w[3]
        else:
            logits=x@w[0]+w[1]
        gates=softmax(logits,axis=1)
        prod=np.einsum("nij,nj->ni",grams,gates)
        energy=np.maximum(np.sum(prod*gates,axis=1),0)+1e-6
        dg=2*prod/(len(x)*energy[:,None])
        dl=gates*(dg-np.sum(gates*dg,axis=1,keepdims=True))
        if hidden:
            dh=(dl@w[2].T)*(1-h*h);grad=[x.T@dh,dh.sum(0),h.T@dl,dl.sum(0)]
        else:
            grad=[x.T@dl,dl.sum(0)]
        return np.log(energy).mean()+1e-4*(flat@flat),np.concatenate([z.ravel() for z in grad])+2e-4*flat
    result=minimize(objective,np.concatenate([z.ravel() for z in arrays]),jac=True,method="L-BFGS-B",
                    options={"maxiter":300,"ftol":1e-9})
    if not np.isfinite(result.fun):
        raise ValueError("Nonfinite fit")
    np.savez(path,mean=mean,scale=scale,**dict(zip(keys,unpack(result.x))))


class CavityDirect(TensorPressureSolver):
    def solve(self,rhs,initial_guess=None):
        return super().solve(rhs)


class HistoryVelocity(AMGSolver):
    def __init__(self,matrix,theta,backend,rtol,c,ramp,mode,folder):
        super().__init__(matrix,theta,backend,rtol)
        self.mode=mode
        self.c,self.ramp=c,ramp
        self.starts=[deque(maxlen=DEPTH) for _ in range(2)]
        self.images=[deque(maxlen=DEPTH) for _ in range(2)]
        self.examples=[]
        self.call=0; self.prep_seconds=0.;self.predict_seconds=0.
        self.rows=None
        start=perf_counter()
        if mode in ("collect","sampled"):
            self.rows=np.sort(np.random.default_rng(5120).choice(matrix.shape[0],min(256,matrix.shape[0]),replace=False))
        elif mode=="full_history":
            self.rows=slice(None)
        self.schedule=None
        if mode in ("quadratic","cubic"):
            self.schedule=[[polynomial_weights(min(s-1,DEPTH),2 if mode=="quadratic" else 3)
                            if s>1 else np.zeros(0) for s in range(1,c.steps+1)]]*2
        elif mode in ("lid","lid_scaled"):
            index=3 if mode=="lid" else 4
            self.schedule=[[coefficients(s,ramp/c.dt)[index] for s in range(1,c.steps+1)]]*2
        elif mode in ("linear_model","ann"):
            model=Gates(folder/(mode+".npz"))
            self.schedule=[]
            for component in (0,1):
                x=np.stack([features(c,ramp,s,component) for s in range(1,c.steps+1)])
                mixture=model(x)
                self.schedule.append([mix@coefficients(s,ramp/c.dt) for s,mix in enumerate(mixture,1)])
        self.prep_seconds=perf_counter()-start

    def solve(self,rhs,initial_guess=None):
        component=self.call%2; step=1+self.call//2;self.call+=1
        starts=self.starts[component];images=self.images[component]
        start=perf_counter()
        if starts:
            if self.mode=="collect":
                a=np.column_stack(images)
                bank=coefficients(step,self.ramp/self.c.dt)
                err=rhs[:,None]-a@bank.T
                norm=np.linalg.norm(err[:,0])
                scale=max(norm,np.linalg.norm(rhs)*1e-9,1e-13)
                scaled=err/scale
                coeff=np.linalg.lstsq(a,rhs,rcond=1e-12)[0]
                ideal=np.linalg.norm(rhs-a@coeff)
                ids=self.rows
                ww=np.linalg.lstsq(a[ids],rhs[ids],rcond=1e-9)[0]
                sketched=np.linalg.norm(rhs-a@ww)
                self.examples.append({"x":features(self.c,self.ramp,step,component),"gram":scaled.T@scaled,
                                      "info":[step,component,norm,np.linalg.norm(rhs),ideal,sketched,scale]})
            else:
                if self.mode in ("sampled","full_history"):
                    ww=np.linalg.lstsq(np.column_stack(images),rhs[self.rows],rcond=1e-9)[0]
                else:
                    ww=self.schedule[component][step-1]
                initial_guess=ww[0]*starts[0]
                for weight,sol in zip(ww[1:],list(starts)[1:]):
                    if weight!=0:
                        initial_guess+=weight*sol
        self.predict_seconds+=perf_counter()-start
        out=super().solve(rhs,initial_guess)
        starts.appendleft(out)
        if self.mode=="collect":
            images.appendleft(self.matrix@out)
        elif self.mode in ("sampled","full_history"):
            # The previous converged solve gives A*solution = previous RHS to
            # its normal CG tolerance; no extra full matvec is needed here.
            images.appendleft(rhs[self.rows].copy())
        return out

    def summary(self):
        return {**super().summary(),"policy_setup_seconds":self.prep_seconds,
                "predict_seconds":self.predict_seconds}


def run(case,mode,folder=None):
    start=perf_counter()
    c,ramp=case
    sample=[]
    if mode=="original":
        report,fields,_=lid_cavity.simulate_cavity(c,ramp)
    else:
        base=lid_cavity.Cavity
        active=[]
        def build(cfg):
            d=base(cfg)
            active.append(d)
            return d
        def solver(a,theta,backend,rtol):
            if a is active[0].matrices["pressure"]:
                return CavityDirect(SimpleNamespace(config=c,pressure=active[0].pressure),a)
            if mode=="warm":
                return AMGSolver(a,theta,backend,rtol)
            op=HistoryVelocity(a,theta,backend,rtol,c,ramp,mode,folder)
            if mode=="collect":
                sample.append(op.examples)
            return op
        with patch.object(lid_cavity,"Cavity",build),patch.object(lid_cavity,"AMGSolver",solver):
            report,fields,_=lid_cavity.simulate_cavity(c,ramp)
    wall=perf_counter()-start
    checks={k:max(abs(d[k]) for d in report["diagnostics"]) for k in
            ("cfl","weak_divergence","pressure_mean","wall_error","relative_full_residual")}
    if checks["cfl"]>.5 or checks["weak_divergence"]>1e-9 or checks["wall_error"]!=0 or checks["pressure_mean"]>1e-10:
        raise RuntimeError(f"Cavity physics mismatch: {checks}")
    ops=report["linear"]
    if ops["velocity"]["theta"]!=.5 or ops["velocity"]["solves"]!=2*c.steps or ops["pressure"]["solves"]!=c.steps:
        raise ValueError("Cavity solver contract changed")
    return {"seconds":wall,"linear":ops,"diagnostics":report["diagnostics"],"checks":checks},fields,sample[0] if sample else []


def fit_all(samples,folder):
    folder.mkdir()
    for m in ("ann","linear_model"):
        fit(samples,folder/(m+".npz"),m=="ann")
    return {m:sha(folder/(m+".npz")) for m in ("ann","linear_model")}


def verify(r,fields,ref,ref_fields):
    diff={k:float(np.max(np.abs(f-ref_fields[k]))) for k,f in fields.items()}
    if max(diff["u"],diff["v"])>1e-6 or not np.isfinite(list(diff.values())).all() or diff["p"]>1e-5:
        raise RuntimeError(f"Changed full cavity fields: {diff}")
    for d,other in zip(r["diagnostics"],ref["diagnostics"]):
        if any(abs(d[k]-other[k])>1e-5 for k in ("divergence_l2","kinetic_energy")):
            raise RuntimeError("Diagnostic disagreement")
    r["field_differences"]=diff


def paired(case,folder,seed,index,file):
    def block(order):
        rec,fields={},{}
        for mode in order:
            rec[mode],fields[mode],_=run(case,mode,folder)
        for mode in order:
            verify(rec[mode],fields[mode],rec["original"],fields["original"])
        return {"order":order,"runs":rec}
    rng=np.random.default_rng([seed,index])
    perm=rng.permutation(MODES)
    result={**metadata(case),"readiness":block(list(MODES)),"rounds":[]}
    for i in rng.permutation(10):
        order=perm[(np.array([0,1,9,2,8,3,7,4,6,5])+i)%10].tolist()
        result["rounds"].append(block(order))
        checkpoint(file,result)
    return result


def summary(cases):
    raw=np.array([[[b["runs"][m]["seconds"] for m in MODES] for b in c["rounds"]] for c in cases])
    med=np.median(raw,axis=1)
    rel=np.exp(np.mean(np.log(med/med[:,1,None]),axis=0))
    groups={}
    for i,c in enumerate(cases):
        groups.setdefault(c["config"]["cells"],[]).append(i)
    rng=np.random.default_rng(SEED+518)
    ii=np.concatenate([rng.choice(ids,(3000,len(ids)),replace=True) for ids in groups.values()],axis=1)[:,:,None]
    jj=rng.integers(10,size=(len(ii),len(cases),10))
    bs=np.median(raw[ii,jj],axis=2)
    ann=MODES.index("ann")
    controls=np.delete(np.arange(len(MODES)),ann)
    low=float(np.quantile(1-np.max(np.exp(np.log(bs[:,:,ann,None]/bs[:,:,controls]).mean(1)),axis=1),.05))
    counts={m:sum(np.median([b["runs"][m]["linear"]["velocity"]["iterations"] for b in c["rounds"]]) for c in cases) for m in MODES}
    budget=float(np.mean([np.median([b["runs"]["warm"]["linear"]["velocity"]["solve_seconds"]/b["runs"]["warm"]["seconds"] for b in c["rounds"]]) for c in cases]))
    return {"time_over_direct_warm":dict(zip(MODES,rel.tolist())),"summed_velocity_iterations":counts,
            "paired_lower5_ann_gain_vs_strongest":low,"optimistic_fraction_of_time_all_velocity_solves":budget,
            "cases":[{**metadata((Config(**c["config"]),c["ramp"])),"seconds":dict(zip(MODES,v.tolist()))} for c,v in zip(cases,med)],
            "passed":bool(rel[ann]<=.9 and rel[ann]<min(rel[controls]) and low>0)}


def main(out):
    out=new_directory(out)
    d=protocol();checkpoint(out/"design.json",d)
    training=[(Config(**r["config"]),r["ramp"]) for r in d["training"]]
    all_samples=[];physical=[]
    for i,case in enumerate(training):
        base,bf,_=run(case,"original")
        r,f,samples=run(case,"collect");verify(r,f,base,bf)
        all_samples.append(samples)
        np.savez(out/f"examples-{i:02d}.npz",**{k:np.asarray([s[k] for s in samples]) for k in ("x","gram","info")})
        physical.append({**metadata(case),"checks":r["checks"],"field_differences":r["field_differences"]})
    hashes={}
    residual={m:[] for m in ("warm","quadratic","cubic","lid","lid_scaled","linear_model","ann","sampled","full")}
    for n in SIZES:
        folder=out/f"excluding-{n}"
        hashes[str(n)]=fit_all([s for (c,_),rows in zip(training,all_samples) if c.cells!=n for s in rows],folder)
        glms={m:Gates(folder/(m+".npz")) for m in ("linear_model","ann")}
        for (c,_),rows in zip(training,all_samples):
            if c.cells!=n:
                continue
            for s in rows:
                g=s["gram"]
                step,comp,norm,rhs,ideal,sketch,scale=s["info"]
                if norm<max(1e-13,1e-9*rhs):
                    continue
                for j,m in enumerate(("warm","quadratic","cubic","lid","lid_scaled")):
                    residual[m].append(np.sqrt(max(0,g[j,j]))*scale/norm)
                for m,model in glms.items():
                    w=model(s["x"])
                    residual[m].append(np.sqrt(max(0,w@g@w))*scale/norm)
                residual["full"].append(ideal/norm);residual["sampled"].append(sketch/norm)
    hashes["all"]=fit_all([s for rows in all_samples for s in rows],out/"all-training")
    score={m:float(np.exp(np.log(np.maximum(v,1e-13)).mean())) for m,v in residual.items()}
    checkpoint(out/"training.json",{"geomean_relative_starting_residual":score,"physical":physical,"models":hashes,
                                   "examples":sum(map(len,all_samples)),"nontrivial_examples":len(residual["warm"])})
    print("Cross-fit initial residual",score,flush=True)
    results=[None]*len(training)
    for j,i in enumerate(np.random.default_rng(SEED).permutation(len(results)),1):
        results[i]=paired(training[i],out/f"excluding-{training[i][0].cells}",SEED,int(i),out/f"training-{i:02d}.json")
        print("timed training",j,"/",len(results),flush=True)
    res=summary(results);checkpoint(out/"crossfit.json",res)
    print(res["time_over_direct_warm"],res["summed_velocity_iterations"],"expand",res["passed"],flush=True)
    if res["passed"]:
        reserved=[(Config(**r["config"]),r["ramp"]) for r in d["reserved"]]
        held=[paired(case,out/"all-training",SEED+1,i,out/f"reserved-{i:02d}.json") for i,case in enumerate(reserved)]
        checkpoint(out/"reserved.json",summary(held))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    main(p.parse_args().output)

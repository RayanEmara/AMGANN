"""Train the same velocity-polynomial ANN on actual 208/304/416 Q2/Q1 trajectories."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from benchmark_large_device import SOURCE_HASHES, checkpoint, read_checkpoint, sha
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions
from ns_amg.velocity_polynomial import VelocityPolynomial, fit, interpolate


SIZES=(208,304,416)
VISCOSITIES=(.015,.1,.5)
ARMS=("baseline","sampled","device_least_squares","old_device_ann","new_device_table","new_device_ann")
MODES=("warm","old_ann","new_ann","new_table","time_ann","time_table","full_ls")


def cfg(n,nu):
    return Config(cells=n,viscosity=nu,dt=.00007,steps=24,warm_start=True,rtol=1e-9)


def design():
    return {"training":[asdict(cfg(n,nu)) for n in SIZES for nu in VISCOSITIES],
            "reserved":[asdict(cfg(n,nu)) for n in (280,352) for nu in (.035,.25)],
            "backend":"pyamg","structured":True,"source_sha256":SOURCE_HASHES,"gpu_arms":ARMS,
            "target":"Actual algebraic residual after correcting a warm extrapolated velocity using three diagonally scaled Chebyshev directions. No analytic field targets.",
            "primary":"Same fit() optimizer, initialization, five features, 12 hidden units and matched interpolated coefficient table as the original. Training-only leave-entire-mesh-out scoring.",
            "secondary":"Add a causal time bucket to the same MLP and fit a table with the identical bucket information and residual objective. Buckets: steps 1, 2, 3-4, 5-8, 9-16, 17-24.",
            "residual_metric":"Per-solve corrected residual norm / starting residual norm, measured via its exact full-system Gram and target; floor squared ratio at 1e-14 for roundoff. Equal-case geometric mean of per-case geometric means.",
            "training_trajectory_check":"Additional full numerical trajectories on each held training size at nu=.50, using out-of-mesh weights and a full-domain LS reference. Report real CG iterations and physical field differences vs ordinary warm baseline. No training timing claims.",
            "gpu_screen":"For the size-matched ANN require a 10% lower cross-validated correction residual than old ANN, no worse than the new table on that metric, and fewer total velocity CG iterations than old under the high-viscosity full-trajectory check. The original full residual LS is the matched attainable reference. Do not use reserved cases to choose models."}


def bucket(step):
    return int(np.searchsorted([1,2,4,8,16,24],step,side="left"))


class Collector(VelocityPolynomial):
    def __init__(self):
        super().__init__("collect")
        self.meta=[]
        self.count={"u":0,"v":0}

    def predict(self,component,rhs):
        guess=super().predict(component,rhs)
        if component!="p":
            self.count[component]+=1
            residual=rhs if guess is None else rhs-self.matrix@guess
            self.meta.append((self.count[component],int(component=="v"),np.linalg.norm(rhs),np.linalg.norm(residual)))
        return guess


def collect(config,file):
    p=Collector()
    start=perf_counter()
    report,_,_=simulate(config,"pyamg",structured=True,guess_policy=p,preconditioner_factory=p.bind)
    examples=[np.asarray(col) for col in zip(*p.examples)]
    if len(p.meta)!=2*config.steps or any(not np.isfinite(x).all() for x in [*examples,np.asarray(p.meta)]):
        raise ValueError("Incomplete numerical training trajectory")
    for role,count in (("velocity",2*config.steps),("pressure",config.steps+1)):
        op=report["linear"][role]
        if op["solves"]!=count or op["theta"]!=.5 or not np.isfinite(op["max_relative_residual"]):
            raise ValueError("Training solve audit failed")
    if max(d["weak_divergence"] for d in report["diagnostics"])>1e-8:
        raise ValueError("Training projection failed")
    np.savez(file,x=examples[0],gram=examples[1],target=examples[2],prior=examples[3],stage=examples[4],
             meta=np.asarray(p.meta))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)/2**30
    return {"config":asdict(config),"seconds":perf_counter()-start,"process_high_water_rss_GiB":peak,
            "examples":len(p.examples),"file_sha256":sha(file),"linear":report["linear"],
            "max_weak_divergence":max(d["weak_divergence"] for d in report["diagnostics"]),
            "max_cfl":max(d["cfl"] for d in report["diagnostics"])}


def examples(data,conditioned=False):
    for cfg,d in data:
        for x,g,t,p,s,meta in zip(d["x"],d["gram"],d["target"],d["prior"],d["stage"],d["meta"]):
            features=np.r_[x,np.eye(6)[bucket(meta[0])]] if conditioned else x
            yield features,g,t,p,int(s)


def time_table(data,path):
    xs=np.log2(sorted({c.cells for c,_ in data}))
    ys=np.round(np.log2(sorted({c.viscosity*c.dt for c,_ in data})),10)
    table=np.empty((len(xs),len(ys),6,3))
    for c,d in data:
        for i in range(6):
            keep=np.array([bucket(s)==i for s in d["meta"][:,0]])
            g,t,p=d["gram"][keep],d["target"][keep],d["prior"][keep][0]
            def loss(v):
                gv=g@v
                energy=np.maximum(1+(gv-2*t)@v,0)+1e-5
                return np.log(energy).mean()+2e-5*np.sum((v-p)**2),np.mean(2*(gv-t)/energy[:,None],axis=0)+4e-5*(v-p)
            solution=minimize(loss,p,method="L-BFGS-B",jac=True)
            if not np.isfinite(solution.fun):
                raise RuntimeError("Invalid time-matched coefficient fit")
            table[np.searchsorted(xs,np.log2(c.cells)),np.searchsorted(ys,np.round(np.log2(c.viscosity*c.dt),10)),i]=solution.x
    np.savez(path,grid_x=xs,grid_y=ys,table=table)


def models(data,directory):
    directory.mkdir()
    fit(list(examples(data)),directory/"polynomial.npz")
    fit(list(examples(data,True)),directory/"time-ann.npz")
    time_table(data,directory/"time-table.npz")


def net(x,p,m):
    return p+np.tanh((x-m["mean"])/m["scale"]@m["w1"]+m["b1"])@m["w2"]+m["b2"]


def validate(c,d,paths):
    model={}
    for name,path in paths.items():
        with np.load(path,allow_pickle=False) as f:
            model[name]=dict(f)
    scores={m:[] for m in MODES}
    zero={m:0 for m in MODES}
    for x,g,t,p,s,meta in zip(d["x"],d["gram"],d["target"],d["prior"],d["stage"],d["meta"]):
        b=bucket(meta[0])
        ridge=1e-8*max(1.,np.trace(g))
        weights={"warm":np.zeros(3),"old_ann":net(x,p,model["old"]),"new_ann":net(x,p,model["new"]),
               "new_table":interpolate(x[0],x[1]-2*x[0],int(s),model["new"]),
               "time_ann":net(np.r_[x,np.eye(6)[b]],p,model["time_ann"]),
               "time_table":interpolate(x[0],x[1]-2*x[0],b,model["time_table"]),
               "full_ls":np.linalg.solve(g+ridge*np.eye(3),t+ridge*p)}
        for m,w in weights.items():
            norm=float(np.sqrt(max(1+(g@w-2*t)@w,1e-14)))
            scores[m].append(norm)
            zero[m]+=int(norm*meta[3]<=max(c.rtol*meta[2],1e-13))
    return {"config":asdict(c),"geometric_residual":{m:float(np.exp(np.log(v).mean())) for m,v in scores.items()},
            "median_residual":{m:float(np.median(v)) for m,v in scores.items()},"within_cg_tolerance_at_start":zero,
            "by_step_and_component":scores}


def main(old,out,stage):
    if sha(old/"polynomial.npz")!=SOURCE_HASHES["polynomial.npz"]:
        raise ValueError("38365 weights checksum mismatch")
    if stage=="collect":
        out=new_directory(out)
        checkpoint(out/"design.json",design())
        reports=[]
        for n in SIZES:
            for nu in VISCOSITIES:
                c=cfg(n,nu)
                record=collect(c,out/f"labels-{n}-{nu:g}.npz")
                reports.append(record)
                checkpoint(out/"collection.json",{"backend_versions":versions("pyamg"),"cases":reports})
                print(n,nu,"complete",round(record["seconds"],2),"s; RSS",round(record["process_high_water_rss_GiB"],2),"GiB",flush=True)
        return
    protocol=read_checkpoint(out/"design.json")
    if protocol!=json.loads(json.dumps(design())):
        raise ValueError("Study design changed")
    records=read_checkpoint(out/"collection.json")["cases"]
    if [r["config"] for r in records]!=protocol["training"]:
        raise ValueError("Missing training cases")
    data=[]
    for r in records:
        c=Config(**r["config"]); path=out/f"labels-{c.cells}-{c.viscosity:g}.npz"
        if sha(path)!=r["file_sha256"]:
            raise ValueError("Label hash mismatch")
        with np.load(path,allow_pickle=False) as f:
            data.append((c,dict(f)))
    start=perf_counter(); results=[]
    for n in SIZES:
        parent=out/f"excluding-{n}"
        models([(c,d) for c,d in data if c.cells!=n],parent)
        paths={"old":old/"polynomial.npz","new":parent/"polynomial.npz",
               "time_ann":parent/"time-ann.npz","time_table":parent/"time-table.npz"}
        results.extend(validate(c,d,paths) for c,d in data if c.cells==n)
    models(data,out/"all-training")
    aggregate={m:float(np.exp(np.mean([np.log(r["geometric_residual"][m]) for r in results]))) for m in MODES}
    checkpoint(out/"validation.json",{"cases":results,"geometric_residual":aggregate,"fit_seconds":perf_counter()-start,
           "new_model_sha256":sha(out/"all-training/polynomial.npz"),"new_time_model_sha256":sha(out/"all-training/time-ann.npz"),
           "new_time_table_sha256":sha(out/"all-training/time-table.npz")})
    print("cross-size geometric residual/pre-correction residual",aggregate,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path);p.add_argument("--stage",choices=("collect","fit"),required=True)
    a=p.parse_args(); main(a.source,a.output,a.stage)

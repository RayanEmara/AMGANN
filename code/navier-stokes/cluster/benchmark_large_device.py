"""Frozen large-mesh evaluation of the original 38365 velocity polynomial."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from ns_amg.device_polynomial import DevicePolynomial
from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, versions, write_json
from ns_amg.velocity_polynomial import VelocityPolynomial


ARMS = ("baseline","sampled","device_table","device_chebyshev","device_least_squares","device_ann")
ANN = "device_ann"
SEED = 60731
SOURCE_HASHES = {"design.json":"649b73943a105aa1a410a8a70804ca8d4ec9e25eb6c62962f8a94957b6b336c8",
                 "training.json":"7af331db36976cb9b84fc275183719862e19f13ef1b4d79a0a8275955d5be4a7",
                 "polynomial.npz":"dfd4256ea841dbca3a150765f0f66db3ee52096c428bd9a834ba34c894792722"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def checkpoint(path, data):
    tmp = path.with_suffix(".tmp")
    write_json(tmp,{**data,"sha256":digest(data)})
    tmp.replace(path)


def read_checkpoint(path):
    data=json.loads(path.read_text())
    checksum=data.pop("sha256")
    if digest(data)!=checksum:
        raise ValueError(f"Damaged checkpoint: {path.name}")
    return data


def protocol(smoke=False):
    sizes=(6,8) if smoke else (256,384)
    cases=[asdict(Config(cells=n,viscosity=nu,dt=.00007,steps=3 if smoke else 24,
                         rtol=1e-9,warm_start=True)) for n,nu in
           ((sizes[0],.035),(sizes[1],.25),(sizes[0],.25),(sizes[1],.035))]
    return {"source_job":"38365","source_sha256":SOURCE_HASHES,"cases":cases,"arms":list(ARMS),
            "seed":SEED,"confirmation_seed":SEED+1,"rounds":6,"smoke":smoke,
            "backend":"pyamg" if smoke else "petsc-cuda","structured":True,
            "smoke_mapping":"Host PyAMG polynomial references only; sample contains all rows on these tiny grids. Not native GPU evidence." if smoke else None,
            "timing":"One complete readiness run per arm/case, then six balanced Williams rounds. Include model loading, operator setup and coefficient decisions, all SpMVs, host/device copies and checked CG solves, assembly, physical diagnostics and PETSc cleanup.",
            "criterion":"Across all four cases, equal-case geometric ratio of full simulation medians <=.90 vs warm AMG .5; require lower full time vs all matched conventional arms and a positive paired bootstrap lower 5% savings bound vs the strongest control. Replicate with frozen weights in a new allocation.",
            "comparisons":"CPU sampled vs full device least squares differ in sample size and execution place; that contrast alone cannot identify transfer cost. Device table and Chebyshev use the same polynomial degree and device path as ANN; report all per-case iterations and timings."}


def orders(seed, case_index):
    rng=np.random.default_rng([seed,case_index])
    labels=rng.permutation(ARMS)
    return [labels[(np.array([0,1,5,2,4,3])+offset)%6].tolist() for offset in rng.permutation(6)]


def choose_policy(arm, path, backend):
    if arm=="baseline":
        return None
    if arm=="sampled":
        return VelocityPolynomial("sampled")
    mode=arm.removeprefix("device_")
    if backend=="pyamg":
        return VelocityPolynomial("sampled" if mode=="least_squares" else mode,path)
    return DevicePolynomial(mode,path)


def measure(cfg,arm,path,backend):
    start=perf_counter()
    policy=choose_policy(arm,path,backend)
    load_seconds=perf_counter()-start if arm in ("device_table","device_ann") else 0.
    try:
        report,fields,unused=simulate(cfg,backend,structured=True,guess_policy=policy,
                                preconditioner_factory=policy.bind if policy else None)
    finally:
        if hasattr(policy,"close"):
            policy.close()
    elapsed=perf_counter()-start
    if not np.isfinite(elapsed) or elapsed<=0:
        raise ValueError("Invalid full-wall time")
    for role,expected in (("velocity",2*cfg.steps),("pressure",cfg.steps+1)):
        op=report["linear"][role]
        if op["solves"]!=expected or op["theta"]!=.5 or not np.isfinite(op["max_relative_residual"]):
            raise RuntimeError("Wrong solve count, tolerance report or baseline AMG strength")
        if backend=="petsc-cuda" and (op["preconditioner"],op.get("matrix_type"),op.get("vector_type"))!=("hypre","seqaijcusparse","seqcuda"):
            raise RuntimeError("GPU velocity and pressure require CUDA vectors, cuSPARSE and HYPRE")
    diagnostics=report["diagnostics"]
    if len(diagnostics)!=cfg.steps or any(not np.isfinite(list(d.values())).all() or
            d["weak_divergence"]>1e-8 or d["cfl"]>.5 for d in diagnostics):
        raise RuntimeError("Projection/CFL diagnostic failed")
    return {"seconds":elapsed,"load_seconds":load_seconds,"binding_seconds":report["selection_seconds"],
            "assembly_seconds":report["assembly_seconds"],"linear":report["linear"],
            "coefficients":None if policy is None or arm in ("sampled","device_least_squares")
                           else np.asarray(policy.coefficients).tolist(),
            "observed_max_cfl":max(d["cfl"] for d in diagnostics),"diagnostics":diagnostics}, {k:fields[k] for k in ("u","v","p")}


def paired(cfg,order,path,backend):
    runs,fields={},{}
    for arm in order:
        try:
            runs[arm],fields[arm]=measure(cfg,arm,path,backend)
        except RuntimeError as exc:
            if arm=="baseline" or not str(exc).startswith("CG failed"):
                raise
            runs[arm]={"failure":str(exc)}
    for arm,actual in fields.items():
        diff={k:float(np.max(np.abs(v-fields["baseline"][k]))) for k,v in actual.items()}
        runs[arm]["field_differences"]=diff
        if not np.isfinite(list(diff.values())).all() or max(diff["u"],diff["v"])>1e-6 or diff["p"]>1e-5:
            runs[arm]["failure"]="Final physical fields disagree"
        for d,ref in zip(runs[arm]["diagnostics"],runs["baseline"]["diagnostics"]):
            if any(abs(d[k]-ref[k])>1e-5 for k in ("velocity_l2_error","pressure_l2_error","kinetic_energy","divergence_l2")):
                runs[arm]["failure"]="Per-step physical diagnostics disagree"
    return {"order":order,"runs":runs}


def summarize(packets,allocation,smoke):
    cases=[]; all_times=[]
    for p in packets:
        times=np.array([[r["runs"][a]["seconds"] if "failure" not in r["runs"][a] else np.nan
                         for a in ARMS] for r in p["rounds"]])
        all_times.append(times)
        med=np.median(times,axis=0)
        cases.append({"config":p["config"],"medians":{a:float(v) if np.isfinite(v) else None for a,v in zip(ARMS,med)},
          "within_round_ann_ratios":{a:[float(t[-1]/t[i]) if np.isfinite([t[-1],t[i]]).all() else None for t in times]
                                     for i,a in enumerate(ARMS[:-1])},
          "invalid_runs":{a:int(np.count_nonzero(~np.isfinite(times[:,i]))) for i,a in enumerate(ARMS)}})
    all_times=np.stack(all_times)
    med=np.median(all_times,axis=1)
    ratio=np.exp(np.mean(np.log(med[:,-1,None]/med[:,:-1]),axis=0))
    ok=np.isfinite(all_times).all()
    lower=None
    if ok:
        rng=np.random.default_rng(29184)
        case=rng.integers(4,size=(4000,4,1))
        rounds=rng.integers(6,size=(4000,4,6))
        draws=np.median(all_times[case,rounds],axis=2)
        strongest=np.max(np.exp(np.log(draws[:,:,-1,None]/draws[:,:,:-1]).mean(axis=1)),axis=1)
        lower=float(np.quantile(1-strongest,.05))
    return {"cases":cases,"allocation":allocation,"smoke":smoke,"all_valid":bool(ok),
            "ann_geomean_ratios":{a:float(r) if np.isfinite(r) else None for a,r in zip(ARMS[:-1],ratio)},
            "paired_bootstrap_lower5_gain_vs_strongest":lower,
            "criterion_met":None if smoke else bool(ok and ratio[0]<=.90 and np.max(ratio)<1 and lower>0)}


def run(source,out,smoke=False,confirm=None):
    allocation=os.environ.get("NS_ALLOCATION","local")
    if not smoke and allocation=="local":
        raise ValueError("GPU study requires an allocated GPU job")
    for name,expected in SOURCE_HASHES.items():
        if sha(source/name)!=expected:
            raise ValueError(f"Frozen 38365 source checksum differs: {name}")
    if out.resolve().is_relative_to(source.resolve()) or (confirm and out.resolve().is_relative_to(confirm.resolve())):
        raise ValueError("Results must use a fresh directory outside the sources")
    d=protocol(smoke); backend=d["backend"]
    initial=json.loads((source/"design.json").read_text())
    seen={c["cells"] for c in initial["training"]+initial["tests"]}
    if seen.intersection(c["cells"] for c in d["cases"]) or initial["modes"]!=list(ARMS):
        raise ValueError("The four evaluation meshes must be held out and use the original arms")
    seed=SEED+int(confirm is not None)
    metadata={"allocation":allocation,"phase":"confirmation" if confirm else "primary","seed":seed,
              "source_sha256":SOURCE_HASHES,"design_sha256":digest(d),"versions":versions(backend),
              "stop_epoch":os.environ.get("NS_STOP_EPOCH"),"source_name":os.environ.get("NS_POLY_FROM",str(source))}
    if confirm:
        old=read_checkpoint(confirm/"run.json")
        summary=read_checkpoint(confirm/"summary.json")
        if (read_checkpoint(confirm/"design.json")!=d or old["design_sha256"]!=digest(d)
                or old["source_sha256"]!=SOURCE_HASHES or old["phase"]!="primary" or old["seed"]!=SEED
                or old["allocation"]!=summary["allocation"] or old["allocation"]==allocation
                or [r["config"] for r in summary["cases"]]!=d["cases"]
                or sha(confirm/"polynomial.npz")!=SOURCE_HASHES["polynomial.npz"]):
            raise ValueError("Confirmation requires the complete frozen primary on an independent allocation")
        metadata["confirmed_allocation"]=old["allocation"]
        metadata["confirmed_summary_sha256"]=sha(confirm/"summary.json")
    out=new_directory(out)
    checkpoint(out/"design.json",d); checkpoint(out/"run.json",metadata)
    path=out/"polynomial.npz"
    shutil.copyfile(source/"polynomial.npz",path)
    if sha(path)!=SOURCE_HASHES["polynomial.npz"]:
        raise ValueError("Frozen weight copy failed verification")
    packets=[]
    for i,raw in enumerate(d["cases"]):
        cfg=Config(**raw); sequence=orders(seed,i)
        file=out/f"case-{i}-{cfg.cells}-nu{cfg.viscosity:g}.json"
        packet={"allocation":allocation,"config":raw,"orders":sequence,"rounds":[],
                "readiness":paired(cfg,list(ARMS),path,backend)}
        checkpoint(file,packet)
        for j,order in enumerate(sequence):
            packet["rounds"].append(paired(cfg,order,path,backend))
            checkpoint(file,packet)
            print(f"case {i+1}/4 {cfg.cells} cells viscosity {cfg.viscosity:g}, round {j+1}/6 completed",flush=True)
        packets.append(packet)
    checkpoint(out/"summary.json",summarize(packets,allocation,smoke))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--confirm-from",type=Path)
    p.add_argument("--cpu-smoke",action="store_true")
    args=p.parse_args()
    run(args.source,args.output,args.cpu_smoke,args.confirm_from)

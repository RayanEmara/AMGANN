"""Optional independent GPU audit of the portable 208/304/416 retrain on reserved meshes."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import shutil

import numpy as np

from benchmark_large_device import SOURCE_HASHES, checkpoint, digest, measure, read_checkpoint, sha
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, versions
from train_large_velocity import ARMS, cfg


NEW_SHA="aa131ae6ba055226b0c16705bda3694d7e9d9425669608f6816ecca48baa9747"
SEED=84910
MAP={"baseline":"baseline","sampled":"sampled","device_least_squares":"device_least_squares",
     "old_device_ann":"device_ann","new_device_table":"device_table","new_device_ann":"device_ann"}


def protocol(smoke=False):
    sizes=(6,8) if smoke else (280,352)
    cases=[asdict(cfg(n,nu)) for n in sizes for nu in (.035,.25)]
    if smoke:
        for c in cases:
            c["steps"]=3
    return {"cases":cases,"source_sha256":SOURCE_HASHES,"retrained_model_sha256":NEW_SHA,"arms":list(ARMS),
            "seed":SEED,"confirmation_seed":SEED+1,"rounds":6,"smoke":smoke,"backend":"pyamg" if smoke else "petsc-cuda",
            "timing":"One complete readiness run per arm, then six Williams rounds. Fresh complete simulations, original equations/accuracy, all coefficient loading, setup, decision and correction time included.",
            "criterion":"Equal-case geometric ratio of new ANN full wall medians <=.90 vs fixed warm .5 and <1 vs every matched control. Paired case/round bootstrap lower 5% gain vs strongest control positive, then independently confirm.",
            "local_training":"Numerical PyAMG training trajectories; no GPU duration or reserved test result used for fitting."}


def orders(seed,index):
    rng=np.random.default_rng([seed,index])
    perm=rng.permutation(ARMS)
    return [perm[(np.array([0,1,5,2,4,3])+i)%6].tolist() for i in rng.permutation(6)]


def paired(c,order,old,new,backend):
    runs,fields={},{}
    for arm in order:
        path=old if arm=="old_device_ann" else new
        try:
            runs[arm],fields[arm]=measure(c,MAP[arm],path,backend)
        except RuntimeError as exc:
            if arm=="baseline" or not str(exc).startswith("CG failed"):
                raise
            runs[arm]={"failure":str(exc)}
    for arm,field in fields.items():
        d={k:float(np.max(np.abs(v-fields["baseline"][k]))) for k,v in field.items()}
        runs[arm]["field_differences"]=d
        if not np.isfinite(list(d.values())).all() or max(d["u"],d["v"])>1e-6 or d["p"]>1e-5:
            runs[arm]["failure"]="Final fields disagree"
        for a,b in zip(runs[arm]["diagnostics"],runs["baseline"]["diagnostics"]):
            if any(abs(a[k]-b[k])>1e-5 for k in ("velocity_l2_error","pressure_l2_error","divergence_l2","kinetic_energy")):
                runs[arm]["failure"]="Per-step physics disagreement"
    return {"order":order,"runs":runs}


def summary(packets,allocation,smoke):
    tv=np.stack([np.array([[r["runs"][a]["seconds"] if "failure" not in r["runs"][a] else np.nan
                            for a in ARMS] for r in p["rounds"]]) for p in packets])
    med=np.median(tv,axis=1)
    ratios=np.exp(np.mean(np.log(med[:,-1,None]/med[:,:-1]),axis=0))
    ok=np.isfinite(tv).all()
    lower=None
    if ok:
        rng=np.random.default_rng(21298)
        ix=rng.integers(4,size=(4000,4,1)); j=rng.integers(6,size=(4000,4,6))
        bs=np.median(tv[ix,j],axis=2)
        lower=float(np.quantile(1-np.max(np.exp(np.log(bs[:,:,-1,None]/bs[:,:,:-1]).mean(axis=1)),axis=1),.05))
    def value(x):
        return float(x) if np.isfinite(x) else None
    cases=[{"config":p["config"],"medians":{a:value(v) for a,v in zip(ARMS,med[i])},
            "paired_new_ann_ratios":{a:[value(x) for x in tv[i,:,-1]/tv[i,:,j]] for j,a in enumerate(ARMS[:-1])}}
            for i,p in enumerate(packets)]
    return {"cases":cases,"allocation":allocation,"all_valid":bool(ok),"smoke":smoke,"ann_over_controls":dict(zip(ARMS[:-1],map(value,ratios))),
            "bootstrap_lower5_gain_vs_strongest":lower,"criterion_met":None if smoke else bool(ok and ratios[0]<=.9 and max(ratios)<1 and lower>0)}


def run(old,bundle,out,smoke=False,confirmation=None):
    d=protocol(smoke)
    manifest=read_checkpoint(bundle/"manifest.json")
    if sha(bundle/"polynomial.npz")!=NEW_SHA or manifest["files"]["polynomial.npz"]!=NEW_SHA:
        raise ValueError("Different large-mesh weights")
    for name,h in SOURCE_HASHES.items():
        if sha(old/name)!=h:
            raise ValueError(f"Frozen 38365 artifact changed: {name}")
    if not smoke and manifest["study"]["reserved"]!=d["cases"]:
        raise ValueError("Reserved evaluation changed")
    allocation=os.environ.get("NS_ALLOCATION","local")
    if not smoke and allocation=="local":
        raise ValueError("An allocated GPU is required")
    if any(out.resolve().is_relative_to(p.resolve()) for p in (old,bundle,confirmation) if p):
        raise ValueError("Use a new independent output directory")
    seed=SEED+int(confirmation is not None)
    info={"allocation":allocation,"phase":"confirmation" if confirmation else "primary","seed":seed,
          "design_sha256":digest(d),"versions":versions(d["backend"]),"training_screen_passed":manifest["screen_passed"],
          "training_manifest_sha256":sha(bundle/"manifest.json"),"deadline":os.environ.get("NS_STOP_EPOCH")}
    if confirmation:
        initial=read_checkpoint(confirmation/"run.json")
        compare=read_checkpoint(confirmation/"summary.json")
        if (read_checkpoint(confirmation/"design.json")!=d or initial["phase"]!="primary" or
            initial["seed"]!=SEED or initial["allocation"]==allocation or compare["allocation"]!=initial["allocation"]
            or [c["config"] for c in compare["cases"]]!=d["cases"] or initial["training_manifest_sha256"]!=info["training_manifest_sha256"]):
            raise ValueError("Confirmation needs complete matching primary from another allocation")
        info["confirmed_allocation"]=initial["allocation"]
    out=new_directory(out)
    checkpoint(out/"run.json",info); checkpoint(out/"design.json",d)
    new=out/"retrained.npz"; frozen=out/"38365.npz"
    shutil.copyfile(bundle/"polynomial.npz",new); shutil.copyfile(old/"polynomial.npz",frozen)
    if sha(new)!=NEW_SHA or sha(frozen)!=SOURCE_HASHES["polynomial.npz"]:
        raise ValueError("Weight copy failed verification")
    packets=[]
    for i,raw in enumerate(d["cases"]):
        c=Config(**raw)
        packet={"config":raw,"allocation":allocation,"rounds":[],"orders":orders(seed,i),
                "readiness":paired(c,list(ARMS),frozen,new,d["backend"])}
        f=out/f"case-{i}-{c.cells}-nu{c.viscosity:g}.json"
        checkpoint(f,packet)
        for j,order in enumerate(packet["orders"]):
            packet["rounds"].append(paired(c,order,frozen,new,d["backend"]))
            checkpoint(f,packet)
            print("case",i+1,"/ 4 round",j+1,"/ 6",flush=True)
        packets.append(packet)
    checkpoint(out/"summary.json",summary(packets,allocation,smoke))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path);p.add_argument("bundle",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--cpu-smoke",action="store_true");p.add_argument("--confirm-from",type=Path)
    a=p.parse_args();run(a.old,a.bundle,a.output,a.cpu_smoke,a.confirm_from)

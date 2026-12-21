"""Cross-fitted full-trajectory numerical verification on the highest training viscosity."""
import argparse
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from benchmark_large_device import SOURCE_HASHES, checkpoint, read_checkpoint, sha
from ns_amg.fem import simulate
from ns_amg.velocity_polynomial import VelocityPolynomial, interpolate
from train_large_velocity import SIZES, bucket, cfg, net


class FullResidualLS(VelocityPolynomial):
    """Host full-domain normal equations in the original correction space."""
    def __init__(self):
        super().__init__("sampled")

    def bind(self,d,role,matrix):
        super().bind(d,role,matrix)
        if role=="velocity":
            self.rows=slice(None)
            self.sample_matrix=matrix


class TimePolicy(VelocityPolynomial):
    def __init__(self,mode,path):
        super().__init__("chebyshev")
        self.time_mode=mode
        self.count={"u":0,"v":0}
        with np.load(path,allow_pickle=False) as f:
            self.time_weights=dict(f)

    def bind(self,d,role,matrix):
        super().bind(d,role,matrix)
        if role=="velocity":
            self.schedule=[]
            for step in range(1,d.config.steps+1):
                stage=min(step-1,2); b=bucket(step); x=self.features[stage]
                w=net(np.r_[x,np.eye(6)[b]],self.prior,self.time_weights) if self.time_mode=="time_ann" else interpolate(x[0],x[1]-2*x[0],b,self.time_weights)
                self.schedule.append(w)

    def predict(self,component,rhs):
        if component!="p":
            step=self.count[component]
            self.coefficients[min(step,2)]=self.schedule[step]
            self.count[component]+=1
        return super().predict(component,rhs)


def run_mode(c,mode,old,fold):
    start=perf_counter()
    if mode=="warm":
        policy=None
    elif mode=="full_ls":
        policy=FullResidualLS()
    elif mode.startswith("time_"):
        policy=TimePolicy(mode,fold/("time-ann.npz" if mode=="time_ann" else "time-table.npz"))
    else:
        policy=VelocityPolynomial("table" if mode=="new_table" else "ann",
                                  old/"polynomial.npz" if mode=="old_ann" else fold/"polynomial.npz")
    report,fields,_=simulate(c,"pyamg",structured=True,guess_policy=policy,
                             preconditioner_factory=policy.bind if policy else None)
    record={"seconds":perf_counter()-start,"linear":report["linear"],
            "max_cfl":max(d["cfl"] for d in report["diagnostics"]),
            "max_weak_divergence":max(d["weak_divergence"] for d in report["diagnostics"])}
    if record["max_weak_divergence"]>1e-8:
        raise ValueError("Projection audit failed")
    return record,{k:fields[k] for k in ("u","v","p")}


def main(old,out):
    if sha(old/"polynomial.npz")!=SOURCE_HASHES["polynomial.npz"]:
        raise ValueError("Old model checksum mismatch")
    valid=read_checkpoint(out/"validation.json")
    modes=("warm","old_ann","new_ann","new_table","full_ls","time_ann","time_table")
    cases=[]
    for n in SIZES:
        c=cfg(n,.5); fold=out/f"excluding-{n}"
        case={"config":dict(vars(c)),"runs":{}}
        for m in modes:
            record,field=run_mode(c,m,old,fold)
            if m=="warm":
                reference=field
            diffs={k:float(np.max(np.abs(field[k]-reference[k]))) for k in field}
            if not np.isfinite(list(diffs.values())).all() or max(diffs["u"],diffs["v"])>1e-6 or diffs["p"]>1e-5:
                raise RuntimeError(f"Cross-fit trajectory field mismatch: {n} {m} {diffs}")
            record["field_differences"]=diffs
            case["runs"][m]=record
            checkpoint(out/f"audit-{n}.json",case)
            print(n,m,record["linear"]["velocity"]["iterations"],"velocity iters",round(record["seconds"],2),"s",flush=True)
        cases.append(case)
    total={m:sum(case["runs"][m]["linear"]["velocity"]["iterations"] for case in cases) for m in modes}
    s=valid["geometric_residual"]
    passed=bool(s["new_ann"]<=.9*s["old_ann"] and s["new_ann"]<=s["new_table"] and total["new_ann"]<total["old_ann"])
    checkpoint(out/"iteration-check.json",{"cases":cases,"high_nu_total_velocity_iterations":total,
               "crossfit_geometric_residual":s,"primary_screen_passed":passed,
               "new_weights_sha256":sha(out/"all-training/polynomial.npz"),"source_sha256":SOURCE_HASHES})
    bundle=out/"portable"
    bundle.mkdir()
    hashes={}
    for name in ("polynomial.npz","time-ann.npz","time-table.npz"):
        shutil.copyfile(out/"all-training"/name,bundle/name)
        hashes[name]=sha(bundle/name)
    manifest={"study":read_checkpoint(out/"design.json"),"files":hashes,"screen_passed":passed,
              "training_cases":read_checkpoint(out/"collection.json")["cases"],
              "training_backend":"pyamg","highest_viscosity_crossfit_iterations":total,
              "validation_geometric_residual":s,"evidence_sha256":{name:sha(out/name) for name in
                          ("design.json","collection.json","validation.json","iteration-check.json")}}
    checkpoint(bundle/"manifest.json",manifest)
    print(total,"screen",passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();main(args.source,args.output)

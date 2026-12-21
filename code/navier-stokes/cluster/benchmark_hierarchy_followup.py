"""Preregistered follow-up to the exploratory 208-cell moderately graded result in job 38392."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import ROLES, settings
from benchmark_hierarchy import ACTIONS, checkpoint, inputs, source_design, study_design, validated_labels
from benchmark_selector import VelocitySelector
from ns_amg.fem import Config, simulate
from ns_amg.linear import BoomerChoice, SolverChoice
from ns_amg.pipeline import new_directory, versions


HASHES = {
    "model.npz":"323b3e831813b839e230348b10c8d842d1915ef731b1518a52dc07e6fdbc7522",
    "controls.json":"16ffbf304229ed382582e8246aa8cf6c856c5ca8c968398d7167dff8aee3e67f",
    "labels.json":"9ec360b349d9884ff76f4e60d3f3883555114ea57159e402f14eff92cc1867b7",
    "design.json":"0c51fc6de86e6e309526691b88dc7e688b4bd6a7a2df07bd34841df86d83751c"}
MODES = ("fixed","constant","rule","ann","anchor_pair","knn")
ANCHOR = {"velocity":5,"pressure":2}
SEED = 90827


def protocol(smoke=False):
    cases = [{"group":"replication_anchor", "config":asdict(settings(208,1.,.05,24))}]
    fresh = []
    for i,n in enumerate((184,232)):
        for j,g in enumerate((0.,1.,2.)):
            nu = (.035,.12)[(i+j)%2]
            steps = (16,32)[(i+j+int(j==2))%2]
            fresh.append({"group":"fresh","config":asdict(settings(n,g,nu,steps))})
    rng = np.random.default_rng(SEED)
    cases.extend(fresh[i] for i in rng.permutation(len(fresh)))
    if smoke:
        cases = [{"group":group,"config":asdict(settings(n,g,.035,2))}
                 for group,n,g in (("replication_anchor",6,1.),("fresh",8,.5))]
    for case in cases:
        modes = rng.permutation(MODES)
        # Even-order Williams Latin square: all positions and all 30 directed
        # first-order carryovers occur exactly once within the six rounds.
        case["orders"] = [modes[(np.array([0,1,5,2,4,3])+offset)%6].tolist()
                          for offset in rng.permutation(6)]
    return {"source_job":"38392","source_sha256":HASHES,"seed":SEED,"cases":cases,
            "arms":MODES,"anchor_action_indices":ANCHOR,"actions":study_design()[2]["actions"],
            "primary":"Fresh cases only: equal-case geometric mean of ratios of six-round end-to-end median times. Require at least 10% lower time vs warm 0.5 and lower time vs each other prespecified control.",
            "original_design":"The original all-case study and its global criterion are unchanged. The 208/moderate anchor was selected after reviewing its timing; report separately from fresh-case aggregation.",
            "anchor_endpoint":"Report original fixed/constant/stump comparisons and compare ANN vs the exactly matched hard-coded action pair to expose wall-time variation.",
            "neighbor":"Four closest original training cases separately by role; Euclidean distance in original five features standardized on that role's 24 rows; equal mean of normalized action costs; stable ties resolved by original row order and action order.",
            "timing":"One complete readiness run per arm/case, six Williams rounds. ANN and kNN data load and inference included for each timed simulation. Identical original structured Q2/Q1 and warm CG; no reuse of timings from other allocations.",
            "smoke":smoke,"backend":"pyamg" if smoke else "petsc-cuda",
            "smoke_action_mapping":"PyAMG uses selected scalar only; verifies orchestration, not GPU hierarchy timings." if smoke else None}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(source, out):
    for name, expected in HASHES.items():
        if sha(source/name)!=expected:
            raise ValueError(f"Original 38392 artifact does not match preregistration: {name}")
    training, _, original = study_design()
    source_design(source, original)
    rows, truncated = validated_labels(source,training)
    if truncated or len(rows)!=len(training)*len(ROLES):
        raise ValueError("Incomplete original GPU training labels")
    for name in ("model.npz","controls.json"):
        (out/name).write_bytes((source/name).read_bytes())
    neighbor = {}
    for role in ROLES:
        fit = [r for (cfg,k),r in rows.items() if k==role]
        x = np.array([r["features"] for r in fit])
        neighbor.update({role+"_x":x,role+"_scale":x.std(0).clip(1e-8),
                         role+"_cost":np.array([r["cost_ratio"] for r in fit])})
    np.savez(out/"knn.npz",**neighbor)
    model=VelocitySelector(out/"model.npz")
    anchor=settings(208,1.,.05,24)
    indices={r:int(model.scores(np.asarray(inputs(anchor,r),dtype=np.float32)).argmin()) for r in ROLES}
    if indices!=ANCHOR:
        raise ValueError(f"Frozen model fails the original anchor action check: {indices}")
    return json.loads((out/"controls.json").read_text())


def choice(mode, cfg, role, controls, model):
    if mode=="fixed":
        return 0
    if mode=="anchor_pair":
        return ANCHOR[role]
    if mode=="constant":
        return controls[role]["constant"]
    x=inputs(cfg,role)
    if mode=="rule":
        col,cut,lo,hi=controls[role]["rule"]
        return lo if x[col]<=cut else hi
    if mode=="ann":
        return int(model.scores(np.asarray(x,dtype=np.float32)).argmin())
    if mode=="knn":
        dist=np.sum(((model[role+"_x"]-x)/model[role+"_scale"])**2,axis=1)
        ix=np.argsort(dist,kind="stable")[:4]
        return int(model[role+"_cost"][ix].mean(axis=0).argmin())
    raise ValueError(f"Unknown selector {mode}")


def measure(cfg, mode, out, controls, backend):
    start=perf_counter()
    chosen,decision_seconds={},{}
    model=None
    before_load=perf_counter()
    if mode=="ann":
        model=VelocitySelector(out/"model.npz")
    elif mode=="knn":
        with np.load(out/"knn.npz",allow_pickle=False) as f:
            model=dict(f)
    loaded=perf_counter()-before_load if mode in ("ann","knn") else 0.
    def select(matrix,role,horizon):
        t=perf_counter()
        idx=choice(mode,cfg,role,controls,model)
        chosen[role]=idx
        decision_seconds[role]=perf_counter()-t
        a=ACTIONS[idx]
        return a.theta if backend=="pyamg" and isinstance(a,SolverChoice) else a
    report,fields,_=simulate(cfg,backend,None if mode=="fixed" else select,structured=True)
    elapsed=perf_counter()-start
    if mode=="fixed":
        chosen=dict.fromkeys(ROLES,0)
        decision_seconds=dict.fromkeys(ROLES,0.)
    for role,count in (("velocity",2*cfg.steps),("pressure",cfg.steps+1)):
        op=report["linear"][role]
        a=ACTIONS[chosen[role]]
        theta=a.theta if isinstance(a,SolverChoice) else a
        if op["solves"]!=count or op["theta"]!=theta or not np.isfinite(op["max_relative_residual"]):
            raise ValueError(f"Wrong operator/threshold/count for {role}")
        if backend=="petsc-cuda":
            if (op["preconditioner"],op.get("matrix_type"),op.get("vector_type"))!=("hypre","seqaijcusparse","seqcuda"):
                raise ValueError("Original full CUDA/HYPRE path is required")
            if op.get("hierarchy_options")!=(a.options() if isinstance(a,BoomerChoice) else None):
                raise ValueError("Applied hierarchy differs from selected action")
    if not np.isfinite(elapsed) or elapsed<=0:
        raise ValueError("Invalid wall time")
    return {"seconds":elapsed,"load_seconds":loaded,"inference_seconds":decision_seconds,
            "selection_seconds":report["selection_seconds"],"action_indices":chosen,"linear":report["linear"],
            "final_diagnostics":report["diagnostics"][-1]}, {k:fields[k] for k in ("u","v","p")}


def validate_fields(runs,fields):
    for mode,values in fields.items():
        diffs={k:float(np.max(np.abs(v-fields["fixed"][k]))) for k,v in values.items()}
        if not np.isfinite(list(diffs.values())).all() or max(diffs["u"],diffs["v"])>1e-6 or diffs["p"]>1e-5:
            raise RuntimeError(f"Physical field disagreement: {mode} {diffs}")
        runs[mode]["field_differences"]=diffs


def summarize(case,rounds):
    times={m:np.array([r["runs"][m]["seconds"] for r in rounds]) for m in MODES}
    med={m:float(np.median(t)) for m,t in times.items()}
    return {"group":case["group"],"config":case["config"],"wall_medians":med,
            "ann_median_ratio":{m:med["ann"]/v for m,v in med.items() if m!="ann"},
            "ann_paired_ratios":{m:(times["ann"]/t).tolist() for m,t in times.items() if m!="ann"},
            "ann_paired_wins":{m:int(np.sum(times["ann"]<t)) for m,t in times.items() if m!="ann"},
            "median_load_seconds":{m:float(np.median([r["runs"][m]["load_seconds"] for r in rounds])) for m in MODES},
            "median_inference_seconds":{m:float(np.median([sum(r["runs"][m]["inference_seconds"].values()) for r in rounds])) for m in MODES},
            "actions":{m:rounds[0]["runs"][m]["action_indices"] for m in MODES}}


def run(source,output,smoke=False):
    out=new_directory(output)
    allocation=os.environ.get("NS_ALLOCATION","local")
    if not smoke and allocation=="local":
        raise ValueError("A new GPU allocation ID is required")
    d=protocol(smoke)
    backend=d["backend"]
    checkpoint(out/"design.json",d)
    controls=freeze(source,out)
    checkpoint(out/"run.json",{"allocation":allocation,"source":os.environ.get("NS_SOURCE_PATH",str(source)),
               "source_sha256":HASHES,"knn_sha256":sha(out/"knn.npz"),"versions":versions(backend)})
    summaries=[]
    for index,case in enumerate(d["cases"]):
        cfg=Config(**case["config"])
        runs,fields={},{}
        for mode in MODES:
            runs[mode],fields[mode]=measure(cfg,mode,out,controls,backend)
        validate_fields(runs,fields)
        del fields
        packet={"allocation":allocation,"group":case["group"],"config":case["config"],
                "readiness_actions":{m:r["action_indices"] for m,r in runs.items()},"rounds":[]}
        file=out/f"case-{index}-{cfg.cells}-grading{cfg.wall_grading:g}.json"
        checkpoint(file,packet)
        for ri,order in enumerate(case["orders"]):
            runs,fields={},{}
            for mode in order:
                runs[mode],fields[mode]=measure(cfg,mode,out,controls,backend)
                if runs[mode]["action_indices"]!=packet["readiness_actions"][mode]:
                    raise RuntimeError("Frozen decision changed")
            validate_fields(runs,fields)
            del fields
            packet["rounds"].append({"round":ri+1,"order":order,"runs":runs})
            checkpoint(file,packet)
            print(cfg.cells,cfg.wall_grading,"round",ri+1,{m:round(r["seconds"],3) for m,r in runs.items()},flush=True)
        summaries.append(summarize(case,packet["rounds"]))
        checkpoint(out/"progress.json",{"allocation":allocation,"completed_cases":summaries})
    fresh=[c for c in summaries if c["group"]=="fresh"]
    ratios={m:float(np.exp(np.mean([np.log(c["ann_median_ratio"][m]) for c in fresh])))
            for m in MODES if m!="ann"}
    checkpoint(out/"summary.json",{"allocation":allocation,"smoke":smoke,"anchor":summaries[0],
               "fresh":fresh,"all_fresh_ann_median_ratios":ratios,
               "fresh_criterion_met":None if smoke else bool(ratios["fixed"]<=.90 and all(r<1 for r in ratios.values()))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cpu-smoke",action="store_true",help="Small PyAMG plumbing check using scalar projections of the frozen actions")
    a=p.parse_args()
    run(a.source,a.output,a.cpu_smoke)

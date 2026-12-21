"""Cross velocity and pressure AMG thresholds using measured full simulation wall time."""
import argparse
from dataclasses import asdict
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_warped_thresholds import save, simulate_case
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, versions


GRID = (.025, .1, .3, .5)
PAIRS = tuple(itertools.product(range(4), repeat=2))
BASE = (3, 3)
SEED = 29793
METHODS = ("fixed", "mixed_constant", "warped_constant", "add_rule", "joint_rule", "add_knn", "joint_knn",
           "add_repeat", "joint_repeat", "oracle")


def cases(sizes, warps, viscosities, steps):
    rows = []
    for i,n in enumerate(sizes):
        for j,w in enumerate(warps):
            for k,nu in enumerate(viscosities):
                h = steps[(i+j+k)%2]
                cfg = Config(cells=n,dt=.0025/n,steps=h,viscosity=nu,warm_start=True)
                rows.append({"config":asdict(cfg),"strength":w})
    return rows


def design():
    return {"training":cases((18,30,44),(.18,.72),(.04,.24),(8,24)),
            "reserved":cases((23,37),(.35,.58),(.075,.15),(12,18)),
            "grid":GRID, "backend":"pyamg", "seed":SEED,
            "timing":"Full reference Q2/Q1 warped simulation wall including mesh generation, hierarchy setup, solves and diagnostics. Warm CG for both roles. One discarded full pass over all pairs. Three independently shuffled forward/reverse block pairs. Measure and field-check all 16 combinations six times per case.",
            "fixed_controls":"Warm (.5,.5); training-only mixed-144 constant (.025,.5); archived warped training constant (.025,.3).",
            "reproducibility":"Leave one randomized forward/reverse block pair out; choose full surface optimum and additive row/column marginal optimum from other two pairs. Score both on the same withheld complete simulations.",
            "geometry_controls":"Leave one entire mesh size out, fit per-role marginal additive or joint 16-output cost surfaces on log cells, warp, log diffusion and log horizon; one-split rule and four-nearest-neighbor inverse-squared distances.",
            "gate":"Joint leave-repeat-out selection must reduce full time by >2% vs additive and best geometry/constant control, by >10% vs fixed, and improve over additive on at least two training sizes. Only then expand across new training contexts before frozen-model testing on reserved cases."}


def run(case, iv, ip):
    def choose(cfg, geometry):
        def select(matrix, role, horizon):
            return GRID[iv if role == "velocity" else ip]
        return select
    report, fields, _ = simulate_case(case, None if (iv,ip)==BASE else choose)
    return {"wall":report["seconds"],"iterations":{r:v["iterations"] for r,v in report["linear"].items()},
            "solve":{r:v["solve_seconds"] for r,v in report["linear"].items()},
            "setup":{r:v["setup_seconds"] for r,v in report["linear"].items()},
            "max_residual":{r:v["max_relative_residual"] for r,v in report["linear"].items()},
            "divergence":report["final_diagnostics"]["weak_divergence"]}, fields


def collect(case, rng, target):
    _, reference = run(case,*BASE)
    orders = [rng.permutation(16)]
    for _ in range(3):
        order = rng.permutation(16)
        orders.extend((order,order[::-1]))
    result = {"case":case,"rounds":[]}
    for rep, order in enumerate(orders):
        block = []
        for col in order:
            iv,ip = PAIRS[col]
            record,fields = run(case,iv,ip)
            errs = {f:float(np.max(np.abs(fields[f]-reference[f]))) for f in ("u","v","p")}
            if not np.isfinite(list(errs.values())).all() or max(errs["u"],errs["v"])>1e-6 or errs["p"]>1e-5:
                raise RuntimeError(f"Solver fields disagree in {case}: {errs}")
            record.update(iv=iv,ip=ip,field_differences=errs)
            block.append(record)
        if rep:
            result["rounds"].append(block)
            save(target,result)
    return result


def array(record,field,role=None):
    z = np.empty((len(record["rounds"]),4,4))
    for rep,block in enumerate(record["rounds"]):
        for r in block:
            z[rep,r["iv"],r["ip"]] = r[field][role] if role else r[field]
    return z


def context(case):
    c = case["config"]
    return [np.log2(c["cells"]),case["strength"],np.log2(c["dt"]*c["viscosity"]*c["cells"]**2),np.log2(c["steps"])]


def additive(y):
    return np.mean(y,axis=-1,keepdims=True)+np.mean(y,axis=-2,keepdims=True)-np.mean(y,axis=(-1,-2),keepdims=True)


def best(surface):
    return tuple(int(i) for i in np.unravel_index(np.argmin(surface),surface.shape))


def stump(x,y,z):
    flat = y.reshape(len(y),-1)
    selected = flat.mean(axis=0)
    loss = flat.sum(axis=0).min()
    for col in range(x.shape[1]):
        values = np.unique(x[:,col])
        for cut in (values[1:]+values[:-1])/2:
            left=x[:,col]<=cut
            left_cost,right_cost=flat[left].sum(0),flat[~left].sum(0)
            score = left_cost.min()+right_cost.min()
            if score<loss:
                loss=score
                selected=left_cost if z[col]<=cut else right_cost
    return selected.reshape(y.shape[1:])


def geometry_choices(x,y,z):
    d=np.sum(((x-z)/x.std(0).clip(.001))**2,axis=1)
    idx=np.argsort(d,kind="stable")[:4]
    weights=1/np.maximum(d[idx],1e-8)
    surface=np.einsum("i,ijk->jk",weights/weights.sum(),y[idx])
    # Give the additive stump a separate split for each role. Both estimators
    # see the same physical features and all 16 measured training costs.
    return {"add_knn":best(additive(surface)),"joint_knn":best(surface),
            "add_rule":(int(stump(x,y.mean(axis=2),z).argmin()),int(stump(x,y.mean(axis=1),z).argmin())),
            "joint_rule":best(stump(x,y,z))}


def summarize(records):
    contexts=np.array([context(r["case"]) for r in records])
    wall=np.stack([array(r,"wall") for r in records])
    sizes=np.array([r["case"]["config"]["cells"] for r in records])
    # Normalize within a balanced block when estimating action preferences.
    # Score using original wall seconds on independent withheld blocks.
    norm=wall/wall.mean(axis=(-1,-2),keepdims=True)
    blocks=norm.reshape(len(records),3,2,4,4).mean(axis=2)
    raw=wall.reshape(len(records),3,2,4,4).mean(axis=2)
    counts={r:np.stack([array(t,"iterations",r) for t in records]) for r in ("velocity","pressure")}
    all_cases=[]
    for i,rec in enumerate(records):
        training=sizes!=sizes[i]
        picks=geometry_choices(contexts[training],np.median(blocks[training],axis=1),contexts[i])
        picks.update(fixed=BASE,mixed_constant=(0,3),warped_constant=(0,2))
        rows=[]
        for b in range(3):
            surface=np.delete(blocks[i],b,axis=0).mean(axis=0)
            choices={**picks,"add_repeat":best(additive(surface)),"joint_repeat":best(surface),
                     "oracle":best(raw[i,b])}
            rows.append({"thresholds":{m:[GRID[j],GRID[k]] for m,(j,k) in choices.items()},
                         "wall":{m:float(raw[i,b,j,k]) for m,(j,k) in choices.items()}})
        # Independent estimates of the orthogonal interaction surface. Random
        # timing noise has expected zero product across independent blocks.
        inter=blocks[i]-additive(blocks[i])
        cross=float(np.mean([np.mean(inter[j]*inter[k]) for j,k in ((0,1),(0,2),(1,2))]))
        pcounts=np.median(counts["pressure"][i],axis=0)
        vcounts=np.median(counts["velocity"][i],axis=0)
        all_cases.append({"case":rec["case"],"held_blocks":rows,
            "wall":{m:float(np.mean([b["wall"][m] for b in rows])) for m in METHODS},
            "pressure_iteration_range_over_velocity":np.ptp(pcounts,axis=0).tolist(),
            "velocity_iteration_range_over_pressure":np.ptp(vcounts,axis=1).tolist(),
            "max_iteration_spread_on_identical_pair":max(float(np.ptp(v[i],axis=0).max()) for v in counts.values()),
            "cross_block_interaction_product":cross,"total_interaction_rms":float(np.sqrt(np.mean(inter**2))),
            "median_cell_mad_over_median":float(np.median(np.median(np.abs(wall[i]-np.median(wall[i],axis=0)),axis=0)/np.median(wall[i],axis=0)))})
    def ratios(cases):
        return {m:float(np.exp(np.mean([np.log(c["wall"][m]/c["wall"]["fixed"]) for c in cases]))) for m in METHODS}
    overall=ratios(all_cases)
    fold={str(n):ratios([c for c in all_cases if c["case"]["config"]["cells"]==n]) for n in sorted(set(sizes))}
    strongest=min((m for m in METHODS if m not in ("oracle","joint_repeat","add_repeat")),key=overall.get)
    # Bootstrap training configurations, stratified by mesh; retain the full
    # three-fold out-of-block estimate for each sampled configuration.
    joint=np.array([np.log(c["wall"]["joint_repeat"]/c["wall"]["add_repeat"]) for c in all_cases])
    rng=np.random.default_rng(153)
    draws=np.concatenate([rng.choice(joint[sizes==n],size=(4000,sum(sizes==n)),replace=True) for n in sorted(set(sizes))],axis=1)
    passed=(overall["joint_repeat"]<.98*min(overall["add_repeat"],overall[strongest]) and overall["joint_repeat"]<.90
            and sum(v["joint_repeat"]<v["add_repeat"] for v in fold.values())>=2)
    return {"overall_wall_ratio":overall,"by_size":fold,"strongest_geometry_control":strongest,
            "joint_over_add":overall["joint_repeat"]/overall["add_repeat"],
            "joint_over_add_bootstrap_95":np.exp(np.quantile(draws.mean(axis=1),[.025,.975])).tolist(),
            "reproducible_wall_interaction_rms":float(np.sqrt(max(0.,np.mean([c["cross_block_interaction_product"] for c in all_cases])))),
            "gate_passed":passed,"cases":all_cases}


def main(out):
    out=new_directory(out)
    protocol=design()
    save(out/"design.json",{**protocol,"versions":versions("pyamg")})
    start=perf_counter()
    rng=np.random.default_rng(SEED)
    records=[]
    for i in rng.permutation(len(protocol["training"])):
        records.append(collect(protocol["training"][i],rng,out/f"case-{i:02d}.json"))
        print("completed physical cases",len(records),"/",len(protocol["training"]),flush=True)
    result=summarize(records)
    result["elapsed_seconds"]=perf_counter()-start
    save(out/"screen.json",result)
    print(result["overall_wall_ratio"],"gate",result["gate_passed"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)

"""Pool compatible measured scalar actions across two original structured GPU training studies."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from benchmark_graded import ROLES, THETAS, fit_controls
from benchmark_hierarchy import inputs, source_design, study_design, validated_labels
from benchmark_selector import VelocitySelector, train
from ns_amg.fem import Config
from ns_amg.pipeline import new_directory, write_json
from offline_hierarchy_analysis import paired
from offline_threshold_ranking import read_training


MODES=("fixed","rule","deployed_mlp","target_nn","multitask_nn","target_kernel","multitask_kernel","oracle")
PROTOCOL={
    "sources":"Only graded-38363 and hierarchy-38392 structured CUDA training labels; scalar identities matched by the complete action dictionary.",
    "folds":"For every target training mesh size, remove all rows of that mesh size in both sources. Evaluate only complete target physical cases by sum of measured velocity and pressure replay seconds.",
    "action_basis":"Six Gaussian scalar-theta effects centered at the six original graded thresholds with width .18, centered at bare .5; separate family flags and linear theta interactions for direct interpolation, capped P entries and aggressive coarsening.",
    "context":"log2 cell count, log2(nu*dt*cells^2), wall grading, role and log2 steps, standardized using fit rows; add a weak auxiliary-archive indicator (0.5 for graded).",
    "mask":"Every observed source action contributes exactly once per row; unmeasured actions contribute zero loss and receive no labels.",
    "weight":"Within each role row weight by baseline role share in its paired physical case and 1/(1+(relative-log-MAD/.03)^2), divided by number of measured actions. The auxiliary source receives half the total fitting weight of the target.",
    "nn":"Context-linear skip plus 8 tanh units output action-effect coefficients; masked weighted squared log-cost-ratio loss, weight penalty .001, Adam .01 for 300 steps, seed 834.",
    "kernel":"Exact masked weighted kernel ridge on same measured rows/targets and action basis; context kernel = 1 + Gaussian(standardized-context RMS distance, width 1); action kernel = dot product, penalty .001.",
    "deployment":"Restrict choices to the ten actual target actions; any target action with an observed failure for that role in fitting is disallowed for challengers.",
    "uncertainty":"3,000 paired mesh-stratified physical-case bootstrap samples; resample role repeat blocks across compared actions; out-of-fold selections held fixed. Scores are archived replay costs, not wall time."}


def read_sources(target,aux):
    train_configs,_,design=study_design()
    source_design(target,design)
    r,truncated=validated_labels(target,train_configs)
    if truncated or len(r)!=48:
        raise ValueError("Expected the complete 48-row hierarchy training archive")
    aux_rows,_,_ = read_training(aux)
    d=json.loads((aux/"design.json").read_text())
    if len(aux_rows)!=36 or not d["structured"] or not design["structured"]:
        raise ValueError("Expected the 36-row structured graded archive")
    actions=list(design["actions"])
    scalar_ids=[]
    for t in THETAS:
        action={"preconditioner":"hypre","theta":t}
        if action not in actions:
            actions.append(action)
        scalar_ids.append(actions.index(action))
    if len(actions)!=12 or len(set(scalar_ids)&set(range(10)))!=4:
        raise ValueError("Unexpected scalar-versus-hierarchy action mapping")
    records=[]
    for source,rows,ids in (("target",list(r.values()),list(range(10))),("aux",aux_rows,scalar_ids)):
        groups=paired(rows)
        for key,pair in groups.items():
            if set(pair)!=set(ROLES):
                raise ValueError("Missing role in training config")
            cfg=Config(**json.loads(key))
            if (cfg.x_waves,cfg.y_waves)!=(1,1) or cfg.dt!=.005/cfg.cells or not cfg.warm_start:
                raise ValueError("Archive uses different flow or integration convention")
            fixed=ids.index(0)
            base={role:np.median(row["seconds"][fixed]) for role,row in pair.items()}
            for role,row in pair.items():
                records.append({"source":source,"cfg":cfg,"role":role,"raw":row,"ids":ids,
                                "share":base[role]/sum(base.values()),"x":np.array(inputs(cfg,role))})
    return records,actions


def action_features(actions):
    scalar=np.asarray(THETAS)
    ref=np.exp(-.5*((scalar-.5)/.18)**2)
    out=[]
    for action in actions:
        t=action["theta"]
        family=np.array([action.get("interpolation")=="direct",action.get("max_entries")==2,
                         action.get("aggressive_levels")==1],dtype=float)
        out.append(np.r_[np.exp(-.5*((scalar-t)/.18)**2)-ref,family,family*(t-.5)/.4])
    return np.array(out)


def masked_training(rows,actions):
    raw=np.stack([r["x"] for r in rows])
    mean,scale=raw.mean(axis=0),raw.std(axis=0).clip(.01)
    x=np.column_stack(((raw-mean)/scale,[.5 if r["source"]=="aux" else 0. for r in rows]))
    a=action_features(actions)
    ii,jj,y,w=[],[],[],[]
    banned=np.zeros((2,10),dtype=bool)
    for i,r in enumerate(rows):
        data=r["raw"]
        fixed=r["ids"].index(0)
        base=np.array(data["seconds"][fixed])
        for c,j in enumerate(r["ids"]):
            failed=str(c) in data["failures"]
            if failed:
                if r["source"]=="target":
                    banned[ROLES.index(r["role"]),j]=True
                mad=0.
            else:
                z=np.log(np.array(data["seconds"][c])/base)
                mad=np.median(np.abs(z-np.median(z)))
            ii.append(i); jj.append(j)
            y.append(np.log(data["cost_ratio"][c]))
            w.append(r["share"]/(len(r["ids"])*(1+(mad/.03)**2)))
    i,j,y,w=map(np.asarray,(ii,jj,y,w))
    source=np.array([r["source"] for r in rows])[i]
    for label,mass in (("target",1.),("aux",.5)):
        mask=source==label
        if mask.any():
            w[mask]*=mass/w[mask].sum()
    w/=w.sum()
    return dict(x=x,a=a,i=i,j=j,y=y,w=w,mean=mean,scale=scale,banned=banned)


def context_kernel(x,z):
    d=np.sum(x*x,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2*x@z.T
    return 1+np.exp(-.5*np.maximum(d,0)/x.shape[1])


def fit(rows,actions,path):
    import torch
    from torch import nn
    data=masked_training(rows,actions)
    x,a,i,j,y,w=[data[k] for k in ("x","a","i","j","y","w")]
    # Build the Gram only for entries present in the observational mask.
    xs,acts=x[i],a[j]
    gram=context_kernel(xs,xs)*(acts@acts.T)
    gram.flat[::len(gram)+1]+=.001/w
    alpha=solve(gram,y,assume_a="pos")
    # Collapse the dual coefficients for each supporting geometry for inference.
    kernel_weights=np.zeros((len(x),a.shape[1]))
    np.add.at(kernel_weights,i,alpha[:,None]*acts)
    torch.set_num_threads(1)
    torch.manual_seed(834)
    xt,at,yt,wt=[torch.tensor(t,dtype=torch.float32) for t in (x,a,y,w)]
    it,jt=torch.tensor(i),torch.tensor(j)
    net=nn.Linear(x.shape[1],8)
    coef=nn.Parameter(torch.zeros(1+x.shape[1]+8,a.shape[1]))
    params=[*net.parameters(),coef]
    opt=torch.optim.Adam(params,lr=.01)
    for _ in range(300):
        opt.zero_grad()
        design=torch.cat((torch.ones(len(x),1),xt,torch.tanh(net(xt))),dim=1)
        predicted=((design@coef)[it]*at[jt]).sum(dim=1)
        loss=(wt*(predicted-yt).square()).sum()+.001*sum(p.square().sum() for p in params)
        loss.backward()
        opt.step()
    model={k:data[k] for k in ("a","mean","scale","banned")}
    model.update(support=x,kernel=kernel_weights,w1=net.weight.detach().numpy(),b1=net.bias.detach().numpy(),
                 coef=coef.detach().numpy())
    np.savez(path,**model)
    return model


def scores(record,m,method):
    x=np.r_[(record["x"]-m["mean"])/m["scale"],0.]
    if method=="kernel":
        cs=(context_kernel(x[None,:],m["support"])@m["kernel"])[0]
    else:
        cs=np.r_[1.,x,np.tanh(x@m["w1"].T+m["b1"])]@m["coef"]
    return np.where(m["banned"][ROLES.index(record["role"])],np.inf,m["a"][:10]@cs)


def fit_and_score(training,held,actions,directory):
    directory.mkdir()
    target=[r for r in training if r["source"]=="target"]
    raw=[r["raw"] for r in target]
    deployed=VelocitySelector(train(raw,directory,"production-refit.npz"))
    rules=fit_controls(raw)
    write_json(directory/"rule.json",rules)
    models={key:fit(rows,actions,directory/(key+".npz")) for key,rows in (("target",target),("multitask",training))}
    groups=defaultdict(dict)
    for r in held:
        if r["source"]!="target":
            raise ValueError("Only target records may be scored")
        c,role=r["cfg"],r["role"]
        col,cut,left,right=rules[role]["rule"]
        row=r["raw"]
        s=np.array([t if str(i) not in row["failures"] else (100*np.array(row["seconds"][0])).tolist()
                    for i,t in enumerate(row["seconds"])])
        options=dict(fixed=0,rule=left if r["x"][col]<=cut else right,
                     deployed_mlp=int(deployed.scores(r["x"].astype(np.float32)).argmin()),
                     oracle=int(np.median(s,axis=1).argmin()))
        for key,model in models.items():
            for mode in ("kernel","nn"):
                options[key+"_"+mode]=int(scores(r,model,mode).argmin())
        groups[c][role]=(options,s)
    return groups


def summary(groups):
    rng=np.random.default_rng(38409); b=3000
    cases=[]; bootstrap=[]; split=[]
    for cfg,pair in groups.items():
        times=np.zeros(len(MODES)); draw=np.zeros((len(MODES),b)); separate=np.zeros((2,3)); selected={}
        for role in ROLES:
            options,s=pair[role]
            selected[role]=options
            ids=[options[m] for m in MODES]
            times+=np.median(s[ids],axis=1)
            blocks=rng.integers(0,3,(b,3))
            draw+=np.median(s[ids][:,blocks],axis=-1)
            for k in range(3):
                j=np.delete(s,k,axis=1).mean(axis=1).argmin()
                separate[:,k]+=(s[j,k],s[0,k])
        cases.append({"config":dict(vars(cfg)),"choices":selected,"paired_median_seconds":dict(zip(MODES,times))})
        bootstrap.append(draw)
        split.append(float(np.log(separate[0]/separate[1]).mean()))
    bootstrap=np.array(bootstrap)
    indices=[]
    for n in sorted({c["config"]["cells"] for c in cases}):
        ix=[i for i,c in enumerate(cases) if c["config"]["cells"]==n]
        indices.extend(rng.choice(ix,(len(ix),b)))
    resampled=np.stack([bootstrap[ix,:,np.arange(b)].T for ix in indices])
    orig=np.array([[c["paired_median_seconds"][m] for m in MODES] for c in cases])
    stats={}
    for i,m in enumerate(MODES):
        stats[m]={}
        for control in ("fixed","rule","deployed_mlp","target_nn","target_kernel","multitask_kernel"):
            j=MODES.index(control)
            ratios=orig[:,i]/orig[:,j]
            draws=np.exp(np.mean(np.log(resampled[:,i]/resampled[:,j]),axis=0))
            stats[m][control]={"geometric_ratio":float(np.exp(np.log(ratios).mean())),
                               "median_ratio":float(np.median(ratios)),"pooled_ratio":float(orig[:,i].sum()/orig[:,j].sum()),
                               "wins":int(np.sum(ratios<1)),"ties":int(np.sum(ratios==1)),
                               "paired_bootstrap95":np.quantile(draws,[.025,.975]).tolist(),
                               "projected_gain_if_half_of_wall_is_replay":float(1-np.exp(np.log((1+ratios)/2).mean()))}
    return {"comparisons":stats,"split_repeat_oracle_ratio":float(np.exp(np.mean(split))),"cases":cases}


def main(target,aux,output):
    rows,actions=read_sources(target,aux)
    out=new_directory(output)
    tar=[r for r in rows if r["source"]=="target"]
    sizes=sorted({r["cfg"].cells for r in tar})
    write_json(out/"protocol.json",{**PROTOCOL,"actions":actions,"target_sizes":sizes,
               "source_labels_sha256":{k:hashlib.sha256((d/"labels.json").read_bytes()).hexdigest()
                                       for k,d in (("target",target),("aux",aux))},
               "observed_costs":sum(len(r["ids"]) for r in rows),"rows":len(rows)})
    start=perf_counter()
    held={}; folds=[]
    for size in sizes:
        training=[r for r in rows if r["cfg"].cells!=size]
        test=[r for r in tar if r["cfg"].cells==size]
        held.update(fit_and_score(training,test,actions,out/f"excluded-{size}"))
        folds.append({"held_size":size,"training_target":sum(r["source"]=="target" for r in training),
                      "training_aux":sum(r["source"]=="aux" for r in training),"test_target":len(test)})
    result=summary(held)
    fit_and_score(rows,[],actions,out/"all-training")
    result.update(folds=folds,local_cpu_seconds=perf_counter()-start)
    write_json(out/"results.json",result)
    print({m:round(s["fixed"]["geometric_ratio"],5) for m,s in result["comparisons"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path); p.add_argument("aux",type=Path); p.add_argument("output",type=Path)
    x=p.parse_args()
    main(x.target,x.aux,x.output)

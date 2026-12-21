"""Mesh-held-out hierarchy selector comparison on archived training replays only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import ROLES, fit_controls
from benchmark_hierarchy import source_design, study_design, validated_labels
from benchmark_selector import VelocitySelector, train
from ns_amg.pipeline import new_directory, write_json


METHODS = ("fixed", "rule", "deployed_mlp", "ridge", "structured_mlp", "oracle")
PROTOCOL = {"folds": "Exclude entire training size from all fitting, including scaling and noise weighting.",
            "metric": "Sum selected velocity and pressure median replay seconds for each complete physical case. Primary equal-case geometric ratio, also pooled seconds.",
            "deployed": "Original eight-unit cost MLP and original per-role one-split rule, train-only.",
            "action_basis": "Centered linear/quadratic/cubic threshold, three option flags, and their threshold interactions.",
            "challenger": "Eight tanh units plus a linear skip on geometry, role, horizon and role interactions; shared additive option/threshold output. One CPU thread; Adam .01, 250 epochs, seed 409, ridge penalty .002.",
            "ridge": "Same action features, linear context, precision weights and training labels; regularization .002.",
            "weights": "Role share of measured paired baseline seconds, times 1/(1+(relative-log-repeat-MAD/.03)^2). For incomplete training configurations use median training share for same role and horizon.",
            "failures": "100x baseline loss label; any failed action in that role's training data is forbidden in structured/ridge decisions.",
            "uncertainty": "3,000 paired mesh-stratified physical-case bootstraps with within-role resampling of repeat blocks shared across compared actions. Cross-fitted choices held fixed.",
            "held_out_solver_files_read": False}


def paired(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[json.dumps(row["config"], sort_keys=True)][row["role"]] = row
    return groups


def action_basis(actions):
    a = []
    for choice in actions:
        t = (choice["theta"] - .5)/.4
        opts = np.array([choice.get("interpolation") == "direct", choice.get("max_entries", 0) == 2,
                         choice.get("aggressive_levels", 0) == 1], dtype=float)
        a.append(np.r_[t,t*t,t**3,opts,t*opts])
    return np.array(a)


def row_context(row):
    x = np.asarray(row["features"], dtype=float)
    return np.r_[x, x[3] * x[[0,1,2,4]]]


def fit_structure(rows, actions, directory):
    import torch
    from torch import nn

    torch.manual_seed(409)
    torch.set_num_threads(1)
    groups = paired(rows)
    shares = {}
    for key, pair in groups.items():
        if len(pair) == 2:
            baseline = {r: np.median(pair[r]["seconds"][0]) for r in ROLES}
            for r in ROLES:
                shares[key, r] = baseline[r]/sum(baseline.values())
    x, y, w = [], [], []
    blocked = np.zeros((len(ROLES), len(actions)), dtype=bool)
    for key, pair in groups.items():
        for role, row in pair.items():
            share = shares.get((key, role))
            if share is None:
                share = np.median([v for (g, r), v in shares.items()
                                   if r == role and groups[g][r]["config"]["steps"] == row["config"]["steps"]])
            precision = []
            baseline = np.array(row["seconds"][0])
            for j, times in enumerate(row["seconds"]):
                if str(j) in row["failures"]:
                    precision.append(1.)
                    blocked[ROLES.index(role),j] = True
                else:
                    ratios = np.log(np.array(times) / baseline)
                    mad = np.median(np.abs(ratios - np.median(ratios)))
                    precision.append(1 / (1 + (mad/.03)**2))
            x.append(row_context(row))
            y.append(np.log(row["cost_ratio"]))
            w.append(share * np.array(precision))
    x, y, w = map(np.array,(x,y,w))
    mean, scale = x.mean(0), x.std(0).clip(.01)
    z = (x-mean)/scale
    linear = np.column_stack((np.ones(len(z)), z))
    a = action_basis(actions)
    features = np.einsum("ni,aj->naij", linear, a).reshape(y.size,-1)
    weight = w.ravel() / w.sum()
    ridge = np.linalg.solve(features.T @ (weight[:,None]*features) + .002*np.eye(features.shape[1]),
                            features.T @ (weight*y.ravel())).reshape(linear.shape[1], a.shape[1])
    tensors = [torch.as_tensor(arr, dtype=torch.float32) for arr in (z,linear,a,y,w/w.sum())]
    zt, lt, at, yt, wt = tensors
    hidden = nn.Linear(z.shape[1],8)
    coeff = nn.Parameter(torch.zeros((linear.shape[1]+8, a.shape[1])))
    params = [*hidden.parameters(), coeff]
    optimizer = torch.optim.Adam(params, lr=.01)
    for _ in range(250):
        optimizer.zero_grad()
        design = torch.cat((lt, torch.tanh(hidden(zt))), dim=1)
        scores = design @ coeff @ at.T
        loss = (wt*(scores-yt).square()).sum() + .002*(sum(p.square().sum() for p in params))
        loss.backward()
        optimizer.step()
    w1, b1 = [t.detach().numpy() for t in hidden.parameters()]
    model = dict(mean=mean,scale=scale,action=a,banned=blocked,ridge=ridge,
                 w1=w1,b1=b1,coeff=coeff.detach().numpy())
    np.savez(directory/"structured.npz", **model)
    return model


def predict_structure(row, model, mode):
    z = (row_context(row)-model["mean"])/model["scale"]
    x = np.r_[1.,z]
    if mode == "structured_mlp":
        x = np.r_[x,np.tanh(z @ model["w1"].T + model["b1"])]
        scores = x @ model["coeff"] @ model["action"].T
    else:
        scores = x @ model["ridge"] @ model["action"].T
    return int(np.where(model["banned"][ROLES.index(row["role"])], np.inf, scores).argmin())


def choices(training, held, actions, folder):
    folder.mkdir()
    deployed = VelocitySelector(train(training, folder, "deployed.npz"))
    controls = fit_controls(training)
    write_json(folder/"controls.json", controls)
    fitted = fit_structure(training, actions, folder)
    result = []
    for cfg, pair in paired(held).items():
        if len(pair) != 2:
            continue
        decision, costs, raw = {}, dict.fromkeys(METHODS,0.), {}
        for role in ROLES:
            row = pair[role]
            x = row["features"]
            col, cut, left, right = controls[role]["rule"]
            seconds = [t if str(j) not in row["failures"] else (100*np.asarray(row["seconds"][0])).tolist()
                       for j,t in enumerate(row["seconds"])]
            raw[role] = np.array(seconds)
            med = np.median(raw[role], axis=1)
            decision[role] = dict(fixed=0,rule=left if x[col]<=cut else right,
                                  deployed_mlp=int(deployed.scores(np.asarray(x,dtype=np.float32)).argmin()),
                                  ridge=predict_structure(row,fitted,"ridge"),
                                  structured_mlp=predict_structure(row,fitted,"structured_mlp"),
                                  oracle=int(med.argmin()))
            for m,j in decision[role].items():
                costs[m] += med[j]
        result.append({"config":json.loads(cfg), "choices":decision, "seconds":costs, "raw":raw})
    return result


def summarize(records):
    sizes = sorted({r["config"]["cells"] for r in records})
    rng = np.random.default_rng(390)
    b = 3000
    all_cost, boot_cost, repeat_oracle = [], [], []
    for r in records:
        all_cost.append([r["seconds"][m] for m in METHODS])
        bootstrap = np.zeros((len(METHODS),b))
        split = np.zeros((2,3))
        for role, data in r["raw"].items():
            # The two roles were replayed separately. Within either role keep
            # the same repeat blocks across the methods and candidate actions.
            idx = rng.integers(0,3,(b,3))
            picks = [r["choices"][role][m] for m in METHODS]
            bootstrap += np.median(data[picks][:,idx],axis=-1)
            for i in range(3):
                pick = np.delete(data,i,axis=1).mean(axis=1).argmin()
                split[:,i] += (data[pick,i], data[0,i])
        boot_cost.append(bootstrap)
        repeat_oracle.append(np.exp(np.log(split[0]/split[1]).mean()))
    orig, boot = np.asarray(all_cost), np.asarray(boot_cost)
    # Preserve the known mesh-size mix when resampling physical cases.
    indices = []
    for size in sizes:
        pool = [i for i,r in enumerate(records) if r["config"]["cells"]==size]
        indices.extend(rng.choice(pool,(len(pool),b),replace=True))
    resampled = np.stack([boot[idx,:,np.arange(b)].T for idx in indices])
    stats = {}
    for j,m in enumerate(METHODS):
        stats[m] = {}
        for control in ("fixed","rule","ridge","deployed_mlp"):
            k = METHODS.index(control)
            ratios = orig[:,j]/orig[:,k]
            draws = np.exp(np.log(resampled[:,j,:]/resampled[:,k,:]).mean(axis=0))
            stats[m][control] = {"geometric_ratio":float(np.exp(np.log(ratios).mean())),
                "median_ratio":float(np.median(ratios)), "pooled_ratio":float(orig[:,j].sum()/orig[:,k].sum()),
                "wins":int(sum(orig[:,j]<orig[:,k])), "ties":int(sum(orig[:,j]==orig[:,k])),
                "paired_bootstrap_95":np.quantile(draws,[.025,.975]).tolist(),
                "scenario_gain_if_replay_fraction":{str(f):float(1-np.exp(np.log(1+f*(ratios-1)).mean()))
                                                      for f in (.25,.5,.75,1.)}}
    return {"comparison":stats, "choose_two_repeats_score_third_oracle_ratio":float(np.exp(np.log(repeat_oracle).mean()))}


def main(source, output):
    configs, _, design = study_design()
    source_design(source, design)
    saved, truncated = validated_labels(source, configs)
    rows = list(saved.values())
    out = new_directory(output)
    write_json(out/"protocol.json", {**PROTOCOL, "source":str(source.resolve()), "actions":design["actions"],
               "label_count":len(rows), "read_truncated_prefix":truncated,
               "archive_sha256":hashlib.sha256((source/"labels.json").read_bytes()).hexdigest()})
    start = perf_counter()
    sizes = sorted({r["config"]["cells"] for r in rows})
    held = []
    for size in sizes:
        training = [r for r in rows if r["config"]["cells"] != size]
        test = [r for r in rows if r["config"]["cells"] == size]
        held.extend(choices(training,test,design["actions"],out/f"excluded-{size}"))
    result = summarize(held)
    result["by_size"] = {str(n): {m:float(np.exp(np.mean([np.log(r["seconds"][m]/r["seconds"]["fixed"])
                                   for r in held if r["config"]["cells"]==n]))) for m in METHODS} for n in sizes}
    dispersion = []
    for r in rows:
        for j,t in enumerate(r["seconds"]):
            if str(j) not in r["failures"]:
                med = np.median(t)
                dispersion.append(np.median(np.abs(np.array(t)-med))/med)
    result["relative_action_timing_mad"] = dict(zip(("median","p90","max"),np.quantile(dispersion,[.5,.9,1.])))
    result["paired_physical_cases"] = len(held)
    result["selector_fit_seconds"] = perf_counter()-start
    choices(rows,[],design["actions"],out/"all-training")
    write_json(out/"results.json",result)
    write_json(out/"choices.json",[{k:v for k,v in r.items() if k!="raw"} for r in held])
    for m in METHODS:
        print(m, result["comparison"][m]["fixed"]["geometric_ratio"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    main(args.source,args.output)

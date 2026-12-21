"""Independent mixed direct reference and temporal refinement for the smooth-lid cavity."""
from dataclasses import replace

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import splu
from skfem import Basis, ElementQuad1, ElementQuad2, MeshQuad, asm
from skfem.models.poisson import laplace, mass

from ns_amg.fem import Config, divergence_x, divergence_y, load
from ns_amg.lid_cavity import lid_amplitude, simulate_cavity


def reference(cfg, ramp):
    grid = np.linspace(0, 1, cfg.cells+1)
    mesh = MeshQuad.init_tensor(grid, grid)
    v = Basis(mesh, ElementQuad2(), intorder=6)
    q = Basis(mesh, ElementQuad1(), intorder=6)
    boundary = v.get_dofs().all()
    free = np.setdiff1d(np.arange(v.N), boundary)
    mass_v, mass_p = asm(mass, v), asm(mass, q)
    D = diags(np.asarray(mass_v.sum(axis=1)).ravel())
    A = (D / cfg.dt + cfg.viscosity * asm(laplace, v)).tocsr()
    predict = splu(A[free][:, free].tocsc())
    bx, by = asm(divergence_x, v, q), asm(divergence_y, v, q)
    # Independent three-field mixed projection, without constructing a Schur complement.
    df = D.tocsr()[free][:, free]
    gf, hf = bx[1:, free], by[1:, free]
    system = bmat([[df, None, -cfg.dt*gf.T],
                   [None, df, -cfg.dt*hf.T],
                   [gf, hf, None]], format="csc")
    project = splu(system)
    u = np.zeros(v.N)
    w = np.zeros_like(u)
    lid = np.zeros(v.N)
    x, y = v.doflocs
    for step in range(1, cfg.steps+1):
        uh, wh = v.interpolate(u), v.interpolate(w)
        lid[y==1] = lid_amplitude(step*cfg.dt, ramp)*16*x[y==1]**2*(1-x[y==1])**2
        convection = [asm(load, v, value=uh*z.grad[0]+wh*z.grad[1]) for z in (uh, wh)]
        us = predict.solve((D @ u/cfg.dt - convection[0] - A @ lid)[free])
        vs = predict.solve((D @ w/cfg.dt - convection[1])[free])
        data = np.concatenate((df @ us, df @ vs, -(bx @ lid)[1:]))
        corrected_u, corrected_v, p_free = np.split(project.solve(data), [len(free), 2*len(free)])
        u[:] = lid
        u[free], w[free] = corrected_u, corrected_v
        p = np.r_[0., p_free]
        weights = np.asarray(mass_p.sum(axis=1)).ravel()
        p -= weights @ p / weights.sum()
    return {"u": u, "v": w, "p": p}, mass_v, mass_p


def difference(fields, other, mv, mp):
    du, dv, dp = (fields[k]-other[k] for k in ("u", "v", "p"))
    return {"velocity_l2": float(np.sqrt(du @ (mv @ du) + dv @ (mv @ dv))),
            "pressure_l2": float(np.sqrt(dp @ (mp @ dp)))}


def validate():
    cfg = Config(cells=10, steps=16, dt=.006, viscosity=.035, warm_start=True)
    ramp = .048
    ref, mv, mp = reference(cfg, ramp)
    base, fields, _ = simulate_cavity(cfg, ramp)
    direct_difference = difference(ref, fields, mv, mp)
    if max(direct_difference.values()) > 2e-8:
        raise AssertionError(direct_difference)
    history = [r for r in base["diagnostics"]]
    max_checks = {k: max(abs(r[k]) for r in history)
                  for k in ("wall_error", "weak_divergence", "relative_full_residual", "pressure_mean", "cfl")}
    if max_checks["wall_error"] != 0 or max_checks["weak_divergence"] > 1e-9 or max_checks["pressure_mean"] > 1e-11:
        raise AssertionError(max_checks)
    if min(r["kinetic_energy"] for r in history) <= 0:
        raise AssertionError("A moving lid should drive positive kinetic energy")
    fields_dt = [fields]
    for factor in (2, 4, 8):
        refined = replace(cfg, steps=cfg.steps*factor, dt=cfg.dt/factor)
        fields_dt.append(simulate_cavity(refined, ramp, direct=True)[1])
    differences = [difference(a, b, mv, mp) for a, b in zip(fields_dt, fields_dt[1:])]
    orders = [{k: float(np.log2(a[k]/b[k])) for k in a} for a, b in zip(differences, differences[1:])]
    if any(min(pair.values()) < .7 for pair in orders):
        raise AssertionError({"temporal_orders": orders})
    return {"cells": cfg.cells, "ramp": ramp, "viscosity": cfg.viscosity, "final_time": cfg.steps*cfg.dt,
            "step_counts": [16, 32, 64, 128], "independent_mixed_direct_difference": direct_difference,
            "maximum_checks": max_checks, "step_doubling_differences": differences,
            "observed_temporal_orders": orders, "final_kinetic_energy": history[-1]["kinetic_energy"],
            "linear": base["linear"]}


if __name__ == "__main__":
    import json
    print(json.dumps(validate(), indent=2))

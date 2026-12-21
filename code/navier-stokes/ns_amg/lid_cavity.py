"""Transient lid-driven cavity with the repository's Q2/Q1 Chorin projection."""
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from skfem import Basis, ElementQuad1, ElementQuad2, MeshQuad, asm
from skfem.models.poisson import laplace, mass

from .fem import divergence_x, divergence_y
from .linear import AMGSolver


def lid_amplitude(time, ramp):
    """C2 start from rest, continuous through the end of the ramp."""
    z = np.clip(time / ramp, 0.0, 1.0)
    return z**3 * (10 + z * (-15 + 6*z))


class Cavity:
    def __init__(self, cfg):
        if cfg.wall_grading:
            raise ValueError("This cavity study uses uniform squares")
        nodes = np.linspace(0, 1, cfg.cells + 1)
        mesh = MeshQuad.init_tensor(nodes, nodes)
        self.velocity = v = Basis(mesh, ElementQuad2(), intorder=6)
        self.pressure = p = Basis(mesh, ElementQuad1(), intorder=6)
        self.boundary = v.get_dofs().all()
        self.free = f = np.setdiff1d(np.arange(v.N), self.boundary)
        x, y = v.doflocs
        self.lid = np.where(y == 1, 16*x**2*(1-x)**2, 0.0)
        stiffness = asm(laplace, v)
        self.lift = cfg.viscosity * (stiffness @ self.lid)[f]
        self.lump = np.asarray(asm(mass, v).sum(axis=1)).ravel()[f]
        bx, by = asm(divergence_x, v, p), asm(divergence_y, v, p)
        self.lid_divergence = bx @ self.lid
        self.bx, self.by = bx[:, f].tocsr(), by[:, f].tocsr()
        inverse = diags(1 / self.lump)
        self.schur = (self.bx @ inverse @ self.bx.T + self.by @ inverse @ self.by.T).tocsr()
        self.matrices = {"pressure": self.schur[1:, 1:].tocsr(),
                         "velocity": (diags(self.lump / cfg.dt) + cfg.viscosity*stiffness[f][:, f]).tocsr()}
        self.pressure_weights = np.asarray(asm(mass, p).sum(axis=1)).ravel()
        # Uniform rectangles share all basis transforms. Reuse velocity and gradient
        # values from each diagnostic pass in the next step's convection integral.
        self.elements = np.ascontiguousarray(v.element_dofs.T)
        values = np.stack([np.asarray(phi[0])[0] for phi in v.basis])
        gradients = [np.stack([phi[0].grad[k, 0] for phi in v.basis]) for k in (0, 1)]
        self.transform = np.concatenate([values, *gradients], axis=1)
        self.load = np.ascontiguousarray(values.T * v.dx[0, :, None])

    def quadrature(self, values):
        return np.split(values[self.elements] @ self.transform, 3, axis=1)

    def convection(self, u, v, gx, gy):
        local = (u*gx + v*gy) @ self.load
        return np.bincount(self.elements.ravel(), weights=local.ravel(),
                           minlength=self.velocity.N)[self.free]


def simulate_cavity(cfg, ramp, selector=None, *, capture=False, direct=False):
    """Return timed physics report, final full fields, and optional warm-replay RHSs."""
    if ramp <= 0 or not np.isfinite(ramp) or not cfg.warm_start:
        raise ValueError("Require a positive finite ramp and a warm-started benchmark")
    start = perf_counter()
    d = Cavity(cfg)
    setup = perf_counter() - start
    solvers, histories = {}, {}
    snapshots = {role: [] for role in d.matrices}
    selected = {}
    try:
        for role, matrix in d.matrices.items():
            if direct:
                solvers[role] = splu(matrix.tocsc())
            else:
                selected[role] = float(selector(role) if selector else .5)
                solvers[role] = AMGSolver(matrix, selected[role], "pyamg", cfg.rtol)

        def solve(role, rhs, component):
            if capture:
                snapshots[role].append(rhs.copy())
            if direct:
                return solvers[role].solve(rhs)
            older, recent = histories.get(component, (None, None))
            guess = recent if older is None else 2*recent - older
            out = solvers[role].solve(rhs, initial_guess=guess)
            histories[component] = (recent, out)
            return out

        # Zero initial data already satisfy both the boundary and discrete divergence.
        u = np.zeros(d.velocity.N)
        v = np.zeros_like(u)
        p = np.zeros(d.pressure.N)
        uh, ux, uy = d.quadrature(u)
        vh, vx, vy = d.quadrature(v)
        diagnostics = []
        for step in range(1, cfg.steps + 1):
            t = step * cfg.dt
            amplitude = lid_amplitude(t, ramp)
            # Explicit transport uses the full preceding field, including the old lid.
            # Implicit diffusion uses the prescribed new boundary in the predictor.
            rhs_u = d.lump*u[d.free]/cfg.dt - amplitude*d.lift - d.convection(uh, vh, ux, uy)
            rhs_v = d.lump*v[d.free]/cfg.dt - d.convection(uh, vh, vx, vy)
            us, vs = solve("velocity", rhs_u, "u"), solve("velocity", rhs_v, "v")
            div = d.bx @ us + d.by @ vs + amplitude*d.lid_divergence
            full_rhs = -div / cfg.dt
            if abs(full_rhs.sum()) > 1e-12 * max(1., np.linalg.norm(full_rhs, 1)):
                raise ArithmeticError("The lid introduced a nonzero net normal flux")
            p[0] = 0
            p[1:] = solve("pressure", full_rhs[1:], "p")
            residual = float(np.linalg.norm(d.schur @ p - full_rhs))
            norm_rhs = np.linalg.norm(full_rhs)
            if residual > 10 * max(cfg.rtol * norm_rhs, 1e-13):
                raise ArithmeticError(f"Full pressure residual including the pin row is {residual:g}")
            u[d.free] = us + cfg.dt*(d.bx.T @ p)/d.lump
            v[d.free] = vs + cfg.dt*(d.by.T @ p)/d.lump
            u[d.boundary] = amplitude*d.lid[d.boundary]
            weak_divergence = np.linalg.norm(d.bx @ u[d.free] + d.by @ v[d.free] + amplitude*d.lid_divergence)
            p -= d.pressure_weights @ p / d.pressure_weights.sum()
            uh, ux, uy = d.quadrature(u)
            vh, vx, vy = d.quadrature(v)
            cfl = 2 * cfg.cells * cfg.dt * (max(np.max(np.abs(u)), np.max(np.abs(uh))) +
                                             max(np.max(np.abs(v)), np.max(np.abs(vh))))
            if cfl > .5:
                raise ArithmeticError(f"Cavity explicit-convection CFL exceeded 0.5: {cfl}")
            diagnostics.append({"time": float(t), "cfl": float(cfl),
                                "weak_divergence": float(weak_divergence),
                                "full_residual": residual,
                                "relative_full_residual": residual/max(norm_rhs, 1e-30),
                                "pressure_mean": float(d.pressure_weights @ p / d.pressure_weights.sum()),
                                "wall_error": float(max(np.max(np.abs(u[d.boundary] - amplitude*d.lid[d.boundary])),
                                                        np.max(np.abs(v[d.boundary])))),
                                "divergence_l2": float(np.sqrt(np.sum((ux+vy)**2*d.velocity.dx))),
                                "kinetic_energy": float(.5*np.sum((uh**2+vh**2)*d.velocity.dx))})
        linear = {} if direct else {role: solver.summary() for role, solver in solvers.items()}
    finally:
        if not direct:
            for solver in solvers.values():
                solver.close()
    return ({"seconds": perf_counter()-start, "assembly_seconds": setup, "linear": linear,
             "selected": selected, "diagnostics": diagnostics}, {"u": u, "v": v, "p": p},
            (d.matrices, snapshots))

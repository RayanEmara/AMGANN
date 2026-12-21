"""Q2/Q1, first-order, mass-lumped Chorin projection on a no-slip square.

With B = (q, div v) and diagonal lumped velocity mass D, the discrete
pressure operator is S = B D^-1 B^T.  Using this SAME operator in the
correction guarantees B U_new = 0 to the linear solve tolerance.  It is
the discrete pressure-Poisson operator, not an independently assembled
Laplacian followed by an inconsistent gradient correction.
"""
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from skfem import Basis, BilinearForm, LinearForm, MeshQuad, ElementQuad1, ElementQuad2, asm
from skfem.models.poisson import mass, laplace

from .linear import AMGSolver, BoomerChoice, SolverChoice


@dataclass(frozen=True)
class Config:
    cells: int = 12
    dt: float = 0.002
    steps: int = 5
    viscosity: float = 0.05
    rtol: float = 1e-9
    warm_start: bool = False
    wall_grading: float = 0.0
    x_waves: int = 1
    y_waves: int = 1

    def __post_init__(self):
        if (self.cells < 2 or self.steps < 1 or self.dt <= 0 or self.viscosity <= 0
                or not np.isfinite([self.dt, self.viscosity]).all()):
            raise ValueError("Require cells >= 2, steps >= 1, dt > 0, viscosity > 0")
        if any(not isinstance(k, (int, np.integer)) or k < 1 for k in (self.x_waves, self.y_waves)):
            raise ValueError("Flow wave counts must be positive integers")
        if not 0 < self.rtol < 1:
            raise ValueError("rtol must lie between zero and one")
        if not np.isfinite(self.wall_grading) or self.wall_grading < 0:
            raise ValueError("wall_grading must be finite and nonnegative")


def exact(x, t, x_waves=1, y_waves=1):
    k, l = np.pi * x_waves, np.pi * y_waves
    px, py = k * x[0], l * x[1]
    decay = np.exp(-t)
    # Curl of a no-slip stream function, scaled to bound speeds across modes.
    amplitude = decay / max(x_waves, y_waves)
    u = l * np.sin(px)**2 * np.sin(2 * py) * amplitude
    v = -k * np.sin(2 * px) * np.sin(py)**2 * amplitude
    p = np.cos(px) * np.cos(py) * decay
    return u, v, p


def forcing(x, t, nu, x_waves=1, y_waves=1):
    k, l = np.pi * x_waves, np.pi * y_waves
    px, py = k * x[0], l * x[1]
    sx, sy = np.sin(px), np.sin(py)
    ax, ay = np.sin(2 * px), np.sin(2 * py)
    bx, by = np.cos(2 * px), np.cos(2 * py)
    e = np.exp(-t)
    amplitude = e / max(x_waves, y_waves)
    u = l * sx**2 * ay * amplitude
    v = -k * ax * sy**2 * amplitude
    ux, uy = k * l * ax * ay * amplitude, 2 * l**2 * sx**2 * by * amplitude
    vx, vy = -2 * k**2 * bx * sy**2 * amplitude, -ux
    lap_u = 2 * l * (k**2 * bx - 2 * l**2 * sx**2) * ay * amplitude
    lap_v = 2 * k * ax * (2 * k**2 * sy**2 - l**2 * by) * amplitude
    return (-u + u * ux + v * uy - nu * lap_u - k * sx * np.cos(py) * e,
            -v + u * vx + v * vy - nu * lap_v - l * np.cos(px) * sy * e)


@BilinearForm
def divergence_x(u, q, w):
    return u.grad[0] * q


@BilinearForm
def divergence_y(u, q, w):
    return u.grad[1] * q


@LinearForm
def load(v, w):
    return w.value * v


class Discretization:
    def __init__(self, config, *, mesh=None):
        self.config = config
        self.flow_modes = (config.x_waves, config.y_waves)
        nodes = np.linspace(0, 1, config.cells + 1)
        y_nodes = nodes
        if config.wall_grading:
            strength = config.wall_grading
            y_nodes = 0.5 * (1 + np.tanh(strength * (2 * nodes - 1)) / np.tanh(strength))
            if np.any(np.diff(y_nodes) <= 0):
                raise ValueError("wall_grading produced a degenerate mesh")
        self.min_dy = float(np.min(np.diff(y_nodes)))
        if mesh is None:
            mesh = MeshQuad.init_tensor(nodes, y_nodes)
        elif config.wall_grading or not isinstance(mesh, MeshQuad) or mesh.nelements != config.cells**2:
            raise ValueError("Provide a compatible custom quadrilateral mesh with wall_grading=0")
        self.velocity = Basis(mesh, ElementQuad2(), intorder=6)
        self.pressure = Basis(mesh, ElementQuad1(), intorder=6)
        self.boundary = self.velocity.get_dofs().all()
        self.free = np.setdiff1d(np.arange(self.velocity.N), self.boundary)
        consistent_mass = asm(mass, self.velocity)
        self.lump = np.asarray(consistent_mass.sum(axis=1)).ravel()[self.free]
        if np.any(self.lump <= 0):
            raise ValueError("Lumped mass must be positive")
        stiffness = asm(laplace, self.velocity)[self.free][:, self.free]
        self.predictor = (diags(self.lump / config.dt) + config.viscosity * stiffness).tocsr()
        self.bx = asm(divergence_x, self.velocity, self.pressure)[:, self.free].tocsr()
        self.by = asm(divergence_y, self.velocity, self.pressure)[:, self.free].tocsr()
        self.schur = (self.bx @ diags(1 / self.lump) @ self.bx.T
                      + self.by @ diags(1 / self.lump) @ self.by.T).tocsr()
        # Pressure p_0 = 0 removes its constant nullspace, preserving symmetry.
        self.pressure_matrix = self.schur[1:, 1:].tocsr()
        self.pressure_weights = np.asarray(asm(mass, self.pressure).sum(axis=1)).ravel()

    def expand(self, values):
        result = np.zeros(self.velocity.N)
        result[self.free] = values
        return result

    def momentum_rhs(self, u, v, t):
        uf = self.velocity.interpolate(self.expand(u))
        vf = self.velocity.interpolate(self.expand(v))
        fu, fv = forcing(self.velocity.global_coordinates(), t, self.config.viscosity, *self.flow_modes)
        cu = uf * uf.grad[0] + vf * uf.grad[1]
        cv = uf * vf.grad[0] + vf * vf.grad[1]
        return (self.lump * u / self.config.dt + asm(load, self.velocity, value=fu - cu)[self.free],
                self.lump * v / self.config.dt + asm(load, self.velocity, value=fv - cv)[self.free])

    def project(self, u, v, solver):
        divergence = self.bx @ u + self.by @ v
        # Compatibility is inherited from zero normal boundary velocity.
        if abs(divergence.sum()) > 1e-10 * max(1.0, np.linalg.norm(divergence)):
            raise RuntimeError("Incompatible pressure right-hand side")
        rhs = -divergence[1:] / self.config.dt
        p = np.zeros(self.pressure.N)
        p[1:] = solver(rhs)
        u = u + self.config.dt * (self.bx.T @ p) / self.lump
        v = v + self.config.dt * (self.by.T @ p) / self.lump
        p -= np.dot(self.pressure_weights, p) / self.pressure_weights.sum()
        return u, v, p

    def diagnostics(self, u, v, p, t):
        uf = self.velocity.interpolate(self.expand(u))
        vf = self.velocity.interpolate(self.expand(v))
        ue, ve, _ = exact(self.velocity.global_coordinates(), t, *self.flow_modes)
        ph = self.pressure.interpolate(p)
        _, _, pe = exact(self.pressure.global_coordinates(), t, *self.flow_modes)
        return {
            "time": t,
            "velocity_l2_error": float(np.sqrt(np.sum(((uf - ue)**2 + (vf - ve)**2) * self.velocity.dx))),
            "pressure_l2_error": float(np.sqrt(np.sum((ph - pe)**2 * self.pressure.dx))),
            "weak_divergence": float(np.linalg.norm(self.bx @ u + self.by @ v)),
            "divergence_l2": float(np.sqrt(np.sum((uf.grad[0] + vf.grad[1])**2 * self.velocity.dx))),
            "kinetic_energy": float(0.5 * np.sum((uf**2 + vf**2) * self.velocity.dx)),
        }


def simulate(config, backend="petsc", selector=None, capture=False, *, guess_policy=None, structured=False,
             preconditioner_factory=None, mesh=None, direct_pressure_factory=None):
    """Run the projection scheme. Custom mesh drivers must also check their physical CFL.

    An optional direct pressure solver owns its setup, solves, summary, and cleanup.
    """
    if mesh is not None and structured:
        raise ValueError("Custom meshes require reference element quadrature")
    if guess_policy is not None and not config.warm_start:
        raise ValueError("A guess policy requires warm_start=True")
    start = perf_counter()
    if structured:
        from .structured import StructuredDiscretization
        d = StructuredDiscretization(config)
    else:
        d = Discretization(config) if mesh is None else Discretization(config, mesh=mesh)
    assembly_seconds = perf_counter() - start
    matrices = {"velocity": d.predictor, "pressure": d.pressure_matrix}
    selection_seconds = {}
    solvers = {}
    snapshots = {role: [] for role in matrices}
    try:
        for role, matrix in matrices.items():
            if role == "pressure" and direct_pressure_factory is not None:
                selection_seconds[role] = 0.0
                solvers[role] = direct_pressure_factory(d, matrix)
                continue
            ts = perf_counter()
            horizon = 2 * config.steps if role == "velocity" else config.steps + 1
            choice = selector(matrix, role, horizon) if selector else 0.5
            if not isinstance(choice, SolverChoice):
                choice = SolverChoice(theta=choice)
            kwargs = {"preconditioner": choice.preconditioner}
            if isinstance(choice, BoomerChoice):
                kwargs["hierarchy_choice"] = choice
            if preconditioner_factory is not None:
                kwargs["preconditioning_matrix"] = preconditioner_factory(d, role, matrix)
            selection_seconds[role] = perf_counter() - ts
            solvers[role] = AMGSolver(matrix, choice.theta, backend, config.rtol, **kwargs)

        history = {}

        def solve(role, rhs, component):
            if capture:
                snapshots[role].append(rhs.copy())
            if not config.warm_start or (role == "pressure" and direct_pressure_factory is not None):
                return solvers[role].solve(rhs)
            if guess_policy is not None:
                guess = guess_policy.predict(component, rhs)
                solution = solvers[role].solve(rhs, initial_guess=guess)
                guess_policy.observe(component, rhs, solution)
                return solution
            # Predict only the initial CG iterate. Keep the two velocity components
            # separate and reuse pressure in the pinned linear-system gauge.
            previous, latest = history.get(component, (None, None))
            guess = latest if previous is None else 2 * latest - previous
            solution = solvers[role].solve(rhs, initial_guess=guess)
            history[component] = (latest, solution)
            return solution

        u, v, _ = exact(d.velocity.doflocs[:, d.free], 0, *d.flow_modes)
        # Make the sampled initial condition discretely divergence-free.
        u, v, _ = d.project(u, v, lambda rhs: solve("pressure", rhs, "p"))
        diagnostics = []
        for step in range(1, config.steps + 1):
            cfl = 2 * config.cells * config.dt * (np.max(np.abs(u)) + np.max(np.abs(v)))
            if config.wall_grading:
                cfl = 2 * config.dt * (config.cells * np.max(np.abs(u)) + np.max(np.abs(v)) / d.min_dy)
            if cfl > 0.5:
                raise ValueError(f"Explicit-convection CFL {cfl:.3g} exceeds 0.5; reduce dt")
            t = step * config.dt
            rhs_u, rhs_v = d.momentum_rhs(u, v, t)
            us, vs = solve("velocity", rhs_u, "u"), solve("velocity", rhs_v, "v")
            u, v, p = d.project(us, vs, lambda rhs: solve("pressure", rhs, "p"))
            diagnostics.append({"step": step, "cfl": float(cfl), **d.diagnostics(u, v, p, t)})
        elapsed = perf_counter() - start
        result = {
            "config": asdict(config), "backend": backend,
            "wall_seconds": elapsed, "assembly_seconds": assembly_seconds,
            "selection_seconds": selection_seconds,
            "linear": {role: solver.summary() for role, solver in solvers.items()},
            "diagnostics": diagnostics,
            "dofs": {"velocity_per_component": int(d.velocity.N), "pressure": int(d.pressure.N)},
        }
        fields = {"velocity_coordinates": d.velocity.doflocs,
                  "pressure_coordinates": d.pressure.doflocs,
                  "u": d.expand(u), "v": d.expand(v), "p": p}
        return result, fields, (matrices, snapshots)
    finally:
        for solver in solvers.values():
            solver.close()

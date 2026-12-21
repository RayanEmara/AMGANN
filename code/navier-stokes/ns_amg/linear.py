"""Reusable CG-AMG solvers; no silent direct-solver fallback."""
from dataclasses import dataclass
from time import perf_counter
import itertools
from functools import lru_cache
from pathlib import Path
import re
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

_prefixes = itertools.count()


@lru_cache(maxsize=1)
def check_cuda_build():
    """Check the build used by petsc4py, including hypre's device support."""
    import petsc4py
    from petsc4py import PETSc
    if not PETSc.Sys.hasExternalPackage("cuda") or not PETSc.Sys.hasExternalPackage("hypre"):
        raise RuntimeError("petsc-cuda requires PETSc with CUDA and hypre. Use the cluster GPU image.")
    config = petsc4py.get_config()
    root = Path(config["PETSC_DIR"])
    candidates = [root / config.get("PETSC_ARCH", "") / "include/petscconf.h",
                  root / "include/petscconf.h"]
    header = next((p for p in candidates if p.is_file()), None)
    if header is None or not re.search(r"^#define PETSC_HAVE_HYPRE_DEVICE 1$", header.read_text(), re.M):
        raise RuntimeError("Cannot confirm CUDA-enabled hypre in petscconf.h. Use the cluster GPU image.")


@dataclass(frozen=True)
class SolverChoice:
    preconditioner: str = "hypre"
    theta: float = 0.5


@dataclass(frozen=True)
class BoomerChoice(SolverChoice):
    interpolation: str = "ext+i"
    max_entries: int = 0
    aggressive_levels: int = 0

    def options(self):
        if (self.preconditioner != "hypre" or self.interpolation not in ("ext+i", "direct")
                or self.max_entries < 0 or self.aggressive_levels < 0):
            raise ValueError("Invalid BoomerAMG hierarchy configuration")
        return {"pc_hypre_boomeramg_interp_type": self.interpolation,
                "pc_hypre_boomeramg_P_max": self.max_entries,
                "pc_hypre_boomeramg_agg_nl": self.aggressive_levels}


@dataclass(frozen=True)
class PetscInitialGuess:
    """Upload the ordinary warm guess, then refine it on the PETSc backend."""
    values: np.ndarray | None
    refine: Callable


class AMGSolver:
    def __init__(self, matrix, theta=0.5, backend="petsc", rtol=1e-9, *, preconditioner="hypre",
                 preconditioning_matrix=None, hierarchy_choice=None):
        if not 0 < theta < 1:
            raise ValueError("theta must lie strictly between zero and one")
        if preconditioner not in ("hypre", "jacobi"):
            raise ValueError(f"Unknown preconditioner: {preconditioner}")
        if preconditioner == "jacobi" and backend != "petsc-cuda":
            raise ValueError("Jacobi is supported only on the PETSc CUDA backend")
        self.pc_name = "ruge-stuben" if backend == "pyamg" else preconditioner
        self.matrix = csr_matrix(matrix, dtype=np.float64)
        self.matrix.sort_indices()
        self.theta, self.backend, self.rtol = float(theta), backend, rtol
        self.records = []
        self.hierarchy_choice = hierarchy_choice
        if hierarchy_choice is not None and (backend != "petsc-cuda" or preconditioner != "hypre"):
            raise ValueError("Configurable BoomerAMG hierarchies require PETSc CUDA and hypre")
        start = perf_counter()
        hierarchy_matrix = self.matrix
        custom_cycle = isinstance(preconditioning_matrix, LinearOperator)
        if custom_cycle:
            if backend != "pyamg" or preconditioning_matrix.shape != self.matrix.shape:
                raise ValueError("Custom cycle requires the CPU backend and the system dimensions")
        elif preconditioning_matrix is not None:
            hierarchy_matrix = csr_matrix(preconditioning_matrix, dtype=np.float64)
            if hierarchy_matrix.shape != self.matrix.shape:
                raise ValueError("Preconditioning matrix must match system dimensions")
            hierarchy_matrix.sort_indices()
        self.pmat = None
        if custom_cycle:
            self.pc_name = "custom-cycle"
            self.preconditioner = preconditioning_matrix
        elif backend == "pyamg":
            import pyamg
            self.hierarchy = pyamg.ruge_stuben_solver(
                hierarchy_matrix, strength=("classical", {"theta": theta}),
                presmoother=("gauss_seidel", {"sweep": "symmetric"}),
                postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
                max_coarse=10,
            )
            self.preconditioner = self.hierarchy.aspreconditioner(cycle="V")
        elif backend in ("petsc", "petsc-cuda"):
            from petsc4py import PETSc
            if backend == "petsc-cuda":
                check_cuda_build()
            self.PETSc = PETSc
            def petsc_matrix(csr):
                mat = PETSc.Mat().createAIJ(
                    size=csr.shape, csr=(csr.indptr.astype(PETSc.IntType),
                                         csr.indices.astype(PETSc.IntType), csr.data),
                    comm=PETSc.COMM_SELF)
                if backend == "petsc-cuda":
                    mat.convert("seqaijcusparse")
                    mat.setVecType("seqcuda")
                return mat

            self.mat = petsc_matrix(self.matrix)
            if preconditioning_matrix is not None:
                self.pmat = petsc_matrix(hierarchy_matrix)
            if backend == "petsc-cuda":
                self.device_rhs, self.device_x = self.mat.createVecs()
                if self.mat.getType() != "seqaijcusparse" or self.device_rhs.getType() != "seqcuda":
                    raise RuntimeError("PETSc failed to allocate cuSPARSE matrix and CUDA vectors")
            self.ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            self.ksp.setOperators(self.mat, self.pmat if self.pmat is not None else self.mat)
            self.ksp.setType("cg")
            self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            self.ksp.setTolerances(rtol=rtol, atol=1e-13, max_it=1000)
            self.ksp.setInitialGuessNonzero(False)
            prefix = f"nsamg{next(_prefixes)}_"
            self.ksp.setOptionsPrefix(prefix)
            pc = self.ksp.getPC()
            options = PETSc.Options()
            if preconditioner == "jacobi":
                pc.setType("jacobi")
                values = {}
            else:
                pc.setType("hypre")
                pc.setHYPREType("boomeramg")
                values = {
                    "pc_hypre_boomeramg_strong_threshold": theta,
                    "pc_hypre_boomeramg_max_iter": 1,
                    "pc_hypre_boomeramg_tol": 0.0,
                    "pc_hypre_boomeramg_relax_type_all": "symmetric-SOR/Jacobi",
                }
                if backend == "petsc-cuda":
                    values.update(pc_hypre_boomeramg_coarsen_type="PMIS",
                                  pc_hypre_boomeramg_interp_type="ext+i",
                                  pc_hypre_boomeramg_relax_type_all="l1scaled-Jacobi")
                if hierarchy_choice is not None:
                    values.update(hierarchy_choice.options())
            try:
                for key, value in values.items():
                    options[prefix + key] = value
                self.ksp.setFromOptions()
                self.ksp.setUp()
                if backend == "petsc-cuda":
                    PETSc.DeviceContext.getCurrent().synchronize()
            finally:
                for key in values:
                    del options[prefix + key]
        else:
            raise ValueError(f"Unknown backend: {backend}")
        self.setup_seconds = perf_counter() - start

    def solve(self, rhs, initial_guess=None):
        rhs = np.asarray(rhs, dtype=np.float64)
        start = perf_counter()
        iterations = 0
        prepared = initial_guess if isinstance(initial_guess, PetscInitialGuess) else None
        if prepared is not None:
            if self.backend == "pyamg":
                raise ValueError("A PETSc initial-guess correction needs a PETSc backend")
            initial_guess = prepared.values
        if self.backend == "pyamg":
            def callback(_):
                nonlocal iterations
                iterations += 1
            x, reason = cg(self.matrix, rhs, x0=initial_guess, M=self.preconditioner,
                           rtol=self.rtol, atol=1e-13, maxiter=1000,
                           callback=callback)
            success = reason == 0
        else:
            if self.backend == "petsc-cuda":
                b, xvec = self.device_rhs, self.device_x
                b.getArray()[:] = rhs
            else:
                b = self.PETSc.Vec().createWithArray(rhs.copy(), comm=self.PETSc.COMM_SELF)
                xvec = b.duplicate()
            try:
                self.ksp.setInitialGuessNonzero(initial_guess is not None or prepared is not None)
                if initial_guess is not None:
                    xvec.getArray()[:] = initial_guess
                if prepared is not None:
                    if initial_guess is None:
                        xvec.set(0)
                    prepared.refine(self.mat, b, xvec)
                self.ksp.solve(b, xvec)
                x = xvec.getArray().copy()
                iterations = self.ksp.getIterationNumber()
                reason = self.ksp.getConvergedReason()
                success = reason > 0
            finally:
                if self.backend == "petsc":
                    b.destroy()
                    xvec.destroy()
        elapsed = perf_counter() - start
        norm_rhs = np.linalg.norm(rhs)
        residual = np.linalg.norm(self.matrix @ x - rhs)
        if not success or not np.isfinite(x).all() or residual > 10 * max(
            self.rtol * norm_rhs, 1e-13
        ):
            raise RuntimeError(f"CG failed: reason={reason}, residual={residual:g}")
        self.records.append({"seconds": elapsed, "iterations": int(iterations),
                             "relative_residual": float(residual / max(norm_rhs, 1e-30))})
        return x

    def close(self):
        if self.backend in ("petsc", "petsc-cuda") and self.ksp is not None:
            if self.backend == "petsc-cuda":
                self.device_rhs.destroy()
                self.device_x.destroy()
            self.ksp.destroy()
            if self.pmat is not None:
                self.pmat.destroy()
            self.mat.destroy()
            self.ksp = None

    def summary(self):
        return {**({"matrix_type": self.mat.getType(), "vector_type": self.device_x.getType()}
                   if self.backend == "petsc-cuda" else {}),
                "preconditioner": self.pc_name, "theta": None if self.pc_name in ("jacobi", "custom-cycle") else self.theta,
                **({"hierarchy_options": self.hierarchy_choice.options()} if self.hierarchy_choice else {}),
                "setup_seconds": self.setup_seconds,
                "solve_seconds": sum(r["seconds"] for r in self.records),
                "solves": len(self.records),
                "iterations": sum(r["iterations"] for r in self.records),
                "max_relative_residual": max(
                    (r["relative_residual"] for r in self.records), default=0.0)}

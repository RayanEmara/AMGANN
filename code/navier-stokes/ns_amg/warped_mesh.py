"""Smooth nonsingular, boundary-fixed distortions of the unit square."""
import numpy as np
from skfem import MeshQuad


def warped_mesh(cells, strength):
    """Build a bilinear quad mesh and certify every physical element.

    The continuous map displaces x by s sin(pi*x)^2 sin(2*pi*y)/(3*pi)
    and y by its negative axis swap. Its displacement gradient has maximum
    row and column sums <= s, so s < 1 bounds the smallest singular value
    of the continuous Jacobian away from zero.
    """
    if cells < 2 or not 0 <= strength < 1:
        raise ValueError("Require at least two cells and 0 <= strength < 1")
    nodes = np.linspace(0, 1, cells + 1)
    base = MeshQuad.init_tensor(nodes, nodes)
    x, y = base.p
    warp = strength / (3 * np.pi)
    mapped = np.array([x + warp * np.sin(np.pi*x)**2 * np.sin(2*np.pi*y),
                       y - warp * np.sin(np.pi*y)**2 * np.sin(2*np.pi*x)])
    boundary = (x == 0) | (x == 1) | (y == 0) | (y == 1)
    mapped[:, boundary] = base.p[:, boundary]
    mesh = MeshQuad(mapped, base.t)

    # Use positive physical x/y orientation (skfem numbers the quad LL,UL,UR,LR).
    # det(J) is affine in the local coordinates of a bilinear quadrilateral;
    # its minimum occurs at a corner. Convexity of the spectral norm bounds
    # norm(J) by its maximum corner value throughout the element.
    p00, p01, p11, p10 = mesh.p[:, mesh.t].transpose(1, 0, 2)
    dets, sigmas = [], []
    for u in (cells * (p10 - p00), cells * (p11 - p01)):
        for v in (cells * (p01 - p00), cells * (p11 - p10)):
            det = u[0]*v[1] - u[1]*v[0]
            trace = np.sum(u*u + v*v, axis=0)
            high = np.sqrt((trace + np.sqrt(np.maximum(trace*trace - 4*det*det, 0))) / 2)
            dets.append(det)
            sigmas.append(high)
    det_low = np.min(dets, axis=0)
    sigma_max = np.max(sigmas, axis=0)
    sigma_low = det_low / sigma_max
    if not np.isfinite(sigma_low).all() or np.min(sigma_low) <= 0:
        raise RuntimeError("A bilinear mesh element has a nonpositive Jacobian")
    return mesh, {"minimum_determinant": float(det_low.min()),
                  "minimum_singular_bound": float(sigma_low.min()),
                  "p90_condition_bound": float(np.quantile(sigma_max / sigma_low, .9))}


def graph_features(matrix, cfg, role, horizon, geometry):
    """Mesh metric and strength-of-connection statistics from at most 256 rows."""
    # Read uniformly spaced CSR rows to cover boundary and Q2 DOF classes.
    idx = np.linspace(0, matrix.shape[0] - 1, min(matrix.shape[0], 256), dtype=int)
    rows = matrix[idx]
    groups = np.repeat(np.arange(len(idx)), np.diff(rows.indptr))
    diagonal = rows.indices == idx[groups]
    weights = np.where(diagonal, 0., np.abs(rows.data))
    strongest = np.maximum.reduceat(weights, rows.indptr[:-1])
    sums = np.add.reduceat(weights, rows.indptr[:-1])
    diag = np.add.reduceat(np.where(diagonal, np.abs(rows.data), 0.), rows.indptr[:-1])
    strong = np.add.reduceat((weights > .25 * strongest[groups]).astype(float), rows.indptr[:-1])
    ratio = sums / np.maximum(diag, 1e-30)
    return np.array([np.log2(matrix.shape[0]), np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
                     np.log2(horizon), float(role == "pressure"), np.mean(ratio),
                     np.quantile(ratio, .9), np.mean(strong),
                     np.mean(strongest / np.maximum(sums, 1e-30)),
                     geometry["p90_condition_bound"], geometry["minimum_singular_bound"]],
                    dtype=np.float32)

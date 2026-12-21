"""Warped-grid pressure preconditioning using a physical transfer and tensor solve."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from .spectral_pressure import axis


def logical_inverse(cells):
    nodes = np.linspace(0, 1, cells+1)
    ax = axis(nodes, exact=True)
    denom = ax.eigenvalues[:, None] + ax.eigenvalues[None, :]
    denom[0, 0] = 1.
    inv = 1/denom
    inv[0, 0] = 0.
    def apply(rhs):
        rhs = np.asarray(rhs).ravel()
        lifted = np.r_[-rhs.sum(), rhs].reshape(cells+1, cells+1)
        coeff = ax.restrict(ax.restrict(lifted).T).T
        pressure = ax.extend(ax.extend(inv*coeff).T).T.ravel()
        return pressure[1:] - pressure[0]
    n = len(nodes)**2-1
    return LinearOperator((n, n), matvec=apply, rmatvec=apply, dtype=float)


def coordinates(d):
    """Coarse coordinates and admissible weights for a constant/affine-exact transfer."""
    cells = d.config.cells
    x, y = d.pressure.doflocs * cells
    i, j = (np.clip(np.floor(z).astype(int), 0, cells-1) for z in (x, y))
    f, g = x-i, y-j
    idx = i*(cells+1)+j
    cols = idx[:, None] + np.array([0, 1, cells+1, cells+2])
    w = np.stack([(1-f)*(1-g), (1-f)*g, f*(1-g), f*g], axis=-1)
    # Marginal weights in each coordinate are fixed by linear precision. The
    # remaining mixed moment can only vary within these nonnegativity bounds.
    lower = -np.minimum(w[:, 0], w[:, 3])
    upper = np.minimum(w[:, 1], w[:, 2])
    return cols, w, lower, upper


def transfer(cols, w, lower, upper, fraction):
    fraction = np.asarray(fraction)
    if not np.all(np.isfinite(fraction) & (abs(fraction) <= 1)):
        raise ValueError('Transfer fractions must be in [-1, 1]')
    delta = np.where(fraction >= 0, fraction*upper, -fraction*lower)
    weights = w + delta[..., None]*np.array([1., -1., -1., 1.])
    p = csr_matrix((weights.ravel(), cols.ravel(), np.arange(0, weights.size+1, 4)),
                   shape=(len(w), len(w)))
    p.eliminate_zeros()
    return p[1:, 1:]


def corrected_inverse(a, reference, p):
    # H=ωD⁻¹, ω<=1/rho(D⁻¹A) from Gershgorin. The symmetric pre/post
    # cycle is HPD: M = 2H-HAH + (I-HA)P B Pᵀ(I-AH), where B is SPD.
    diagonal = a.diagonal()
    bound = np.max(np.asarray(abs(a).sum(axis=1)).ravel()/diagonal)
    h = 1/(bound*diagonal)
    pt = p.T.tocsr()
    def apply(rhs):
        r = np.asarray(rhs).ravel()
        pre = h*r
        residual = r - a @ pre
        coarse = p @ (reference @ (pt @ residual))
        return pre + coarse + h*(residual - a @ coarse)
    return LinearOperator(a.shape, matvec=apply, rmatvec=apply, dtype=float)

"""Rectangular Q2/Q1 pressure preconditioners with the original pinned Schur as A."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator

from .fem import Config, Discretization


def mixed_factors(nodes):
    """Exact one-dimensional Q2/Q1 factors after eliminating wall velocities."""
    h = np.diff(nodes)
    n = len(h)
    pressure = np.arange(n)[:, None] + np.arange(2)
    velocity = 2*np.arange(n)[:, None] + np.arange(3)
    shape = (n, 2, 3)
    i = np.broadcast_to(pressure[:, :, None], shape).ravel()
    j = np.broadcast_to(velocity[:, None, :], shape).ravel()
    lump = np.zeros(2*n+1)
    np.add.at(lump, velocity, h[:, None]*np.array([1, 4, 1])/6)
    inverse_mass = diags(1/lump[1:-1])

    def gram(entries):
        b = coo_matrix((np.broadcast_to(entries, shape).ravel(), (i, j)),
                       shape=(n+1, 2*n+1)).tocsr()[:, 1:-1]
        return (b @ inverse_mass @ b.T).toarray()

    # Rows are Q1 vertex tests; columns are left/middle/right Q2 velocity nodes.
    derivative = np.array([[-5, 4, 1], [-1, -4, 5]])/6
    mixed_mass = np.array([[1, 2, 0], [0, 2, 1]])/6
    return gram(derivative), gram(h[:, None, None]*mixed_mass)


@dataclass
class Axis:
    eigenvalues: np.ndarray
    modes: np.ndarray | None
    inv_root_mass: np.ndarray | None = None

    def restrict(self, arr):
        if self.modes is not None:
            return self.modes.T @ arr
        return dct(self.inv_root_mass[:, None]*arr, type=1, axis=0, norm='ortho')

    def extend(self, arr):
        if self.modes is not None:
            return self.modes @ arr
        return self.inv_root_mass[:, None]*dct(arr, type=1, axis=0, norm='ortho')

    def matrix(self):
        return self.extend(np.eye(len(self.eigenvalues)))


def axis(nodes, exact=False):
    h = np.diff(nodes)
    if exact:
        # S is the Kronecker sum of the generalized (K, M) pairs. M is
        # positive definite once at least two Q2 elements span the interval.
        k, m = mixed_factors(nodes)
        vals, vecs = eigh(k, m)
        vals[0] = 0
        return Axis(vals, vecs)
    masses = (np.r_[0., h]+np.r_[h, 0.])/2
    inv_root = 1/np.sqrt(masses)
    if np.allclose(h, h[0], rtol=1e-12, atol=0):
        k = np.arange(len(nodes))
        vals = 4 * np.sin(np.pi*k/(2*(len(nodes)-1)))**2/h[0]**2
        return Axis(vals, None, inv_root)
    edges = 1/h
    diag = (np.r_[0., edges]+np.r_[edges, 0.]) / masses
    offdiag = -edges*inv_root[:-1]*inv_root[1:]
    vals, vecs = eigh_tridiagonal(diag, offdiag)
    vals[0] = 0
    return Axis(vals, vecs*inv_root[:, None])


def schur_symbol(x, y, ax, ay):
    """Exact diagonal of the true Schur in the *approximate* FV transform."""
    def projected(nodes, transform):
        k, m = mixed_factors(nodes)
        q = transform.matrix()
        return np.sum(q*(k@q), axis=0), np.sum(q*(m@q), axis=0)
    kx, mx = projected(x, ax)
    ky, my = projected(y, ay)
    return kx[:, None]*my + mx[:, None]*ky


def features(cells, grading):
    freq = np.arange(cells+1)/cells
    kx, ky = np.meshgrid(freq, freq, indexing='ij')
    return np.stack((np.full_like(kx, np.log(cells)), np.full_like(kx, grading), kx, ky), axis=-1)


def fit_model(path, sizes, gradings):
    import torch
    from torch import nn

    xrows, yrows = [], []
    frequency = np.linspace(0, 1, 41)
    fq = np.stack(np.meshgrid(frequency, frequency, indexing='ij'), axis=-1)
    table = np.empty((len(sizes), len(gradings), len(frequency), len(frequency)))
    for i, n in enumerate(sizes):
        for j, g in enumerate(gradings):
            d = Discretization(Config(cells=n, wall_grading=g))
            x, y = (np.unique(c) for c in d.pressure.doflocs)
            ax, ay = axis(x), axis(y)
            base = ax.eigenvalues[:, None] + ay.eigenvalues
            target = schur_symbol(x, y, ax, ay)
            base[0, 0] = target[0, 0] = 1.
            log_ratio = np.log(target/base)
            xrows.append(features(n, g).reshape(-1, 4)[1:])
            yrows.append(log_ratio.ravel()[1:])
            freq = np.arange(n+1)/n
            table[i, j] = RegularGridInterpolator((freq, freq), log_ratio)(fq)
    torch.manual_seed(701)
    torch.set_num_threads(1)
    tx = torch.tensor(np.concatenate(xrows), dtype=torch.float32)
    ty = torch.tensor(np.concatenate(yrows), dtype=torch.float32)
    mean, scale = tx.mean(0), tx.std(0)
    tx = (tx-mean)/scale
    net = nn.Sequential(nn.Linear(4, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.004)
    for _ in range(800):
        idx = torch.randint(len(tx), (512,))
        loss = (net(tx[idx]).flatten()-ty[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    params = {f'{key}{i}': val.detach().numpy() for i, layer in enumerate(net[::2])
              for key, val in [('w', layer.weight), ('b', layer.bias)]}
    np.savez(path, **params, mean=mean.numpy(), scale=scale.numpy(), table=table,
             log_sizes=np.log(sizes), grades=gradings, freq=frequency)


def pressure_inverse(d, mode, model_path=None):
    x, y = (np.unique(c) for c in d.pressure.doflocs)
    ax, ay = axis(x, mode == 'exact-tensor'), axis(y, mode == 'exact-tensor')
    symbol = ax.eigenvalues[:, None] + ay.eigenvalues
    if mode == 'schur-diagonal':
        symbol = schur_symbol(x, y, ax, ay)
    elif mode in ('ann', 'table'):
        feats = features(d.config.cells, d.config.wall_grading)
        with np.load(model_path, allow_pickle=False) as model:
            if mode == 'table':
                interpolator = RegularGridInterpolator(
                    (model['log_sizes'], model['grades'], model['freq'], model['freq']),
                    model['table'], bounds_error=False, fill_value=None)
                # The control permits extrapolation in mesh size like the ANN.
                log_ratio = interpolator(feats)
            else:
                z = (feats.astype(np.float32)-model['mean'])/model['scale']
                for j in (0, 1):
                    z = np.tanh(z @ model[f'w{j}'].T + model[f'b{j}'])
                log_ratio = (z @ model['w2'].T + model['b2'])[..., 0]
        symbol *= np.exp(log_ratio)
    elif mode not in ('analytic', 'exact-tensor'):
        raise ValueError(f'Unknown pressure symbol {mode}')
    symbol[0, 0] = 1
    if not np.all(np.isfinite(symbol) & (symbol > 0)):
        raise ValueError('Nonpositive pressure spectral eigenvalue')
    inv = 1/symbol
    inv[0, 0] = 0

    def apply(r):
        # Lift the independent RHS to a compatible Neumann load, solve on
        # the complement of constants, and map back to d's p[0]=0 gauge.
        r = np.asarray(r).ravel()
        full = np.r_[-r.sum(), r].reshape(len(x), len(y))
        coeff = ay.restrict(ax.restrict(full).T).T
        p = ay.extend(ax.extend(coeff*inv).T).T.ravel()
        return p[1:]-p[0]
    n = len(x)*len(y)-1
    return LinearOperator((n, n), matvec=apply, rmatvec=apply, dtype=float)

"""Fit bilinear-support pressure transfers to algebraically smooth test errors."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pyamg
from pyamg.relaxation.relaxation import gauss_seidel
from scipy.spatial import cKDTree

from .fem import Config, Discretization
from .geometric_pressure import Stencil

RIDGE = .01
PROBES = 48


def stencil(x, y, level):
    st = Stencil.build(x, y, level)
    corners = [5, 6, 9, 10]  # enclosing rectangle in the parent 4x4 neighborhood
    w = st.initial[:, corners]
    return replace(st, valid=w > 0, initial=w, neighbors=st.neighbors[:, corners])


def covariance(a, st, seed):
    """Errors surviving SGS are the modes coarse interpolation needs to capture."""
    rng = np.random.default_rng(seed)
    errors = rng.normal(size=(PROBES, a.shape[0]))
    zero = np.zeros(a.shape[0])
    for i, e in enumerate(errors):
        gauss_seidel(a, e, zero, iterations=(1, 3, 6)[i % 3], sweep='symmetric')
        e -= e.mean()
        e /= np.linalg.norm(e)
    coarse = errors[:, st.coarse]
    diff = coarse[:, st.neighbors] - errors[:, st.fine, None]
    diff *= st.valid
    q = np.einsum('pni,pnj->nij', diff, diff)
    # Give equal influence to wall and interior rows on every training mesh.
    normalize = q.diagonal(axis1=1, axis2=2).sum(axis=1) / st.valid.sum(axis=1)
    return q / np.maximum(normalize[:, None, None], np.finfo(float).tiny)


def fit_rows(q, initial):
    """Exact local simplex-constrained least squares, with a bilinear prior."""
    q = q + RIDGE * np.eye(4)
    v = RIDGE * initial
    best, loss = initial.copy(), np.full(len(q), np.inf)
    for size in range(1, 5):
        for active in combinations(range(4), size):
            cols = np.asarray(active)
            ids = np.flatnonzero((initial[:, cols] > 0).all(axis=1))
            if not len(ids):
                continue
            sub = q[ids][:, cols][:, :, cols]
            # Minimize w^T Q w - 2 v^T w under sum(w)=1 for this active set.
            b = np.stack((v[ids][:, cols], np.ones((len(ids), size))), axis=2)
            solved = np.linalg.solve(sub, b)
            s, t = solved[:, :, 0], solved[:, :, 1]
            w = s + t * ((1 - s.sum(axis=1)) / t.sum(axis=1))[:, None]
            energy = np.einsum('ni,nij,nj->n', w, sub, w) - 2*(w*v[ids][:, cols]).sum(axis=1)
            improve = (w.min(axis=1) >= 0) & (energy < loss[ids])
            improved = ids[improve]
            best[improved] = 0
            best[np.ix_(improved, cols)] = w[improve]
            loss[improved] = energy[improve]
    return .9999 * best + .0001 * initial


def train(path, settings, seed=271):
    import torch
    from torch import nn

    all_x, all_w, all_q = [], [], []
    for cells, grading in settings:
        d = Discretization(Config(cells=cells, wall_grading=grading))
        x, y = (np.unique(z) for z in d.pressure.doflocs)
        a = d.schur
        level = 0
        while a.shape[0] > 25:
            st = stencil(x, y, level)
            q = covariance(a, st, seed + 83*cells + 19*level)
            all_x.append(st.features)
            all_w.append(st.initial)
            all_q.append(q)
            p = st.assemble(fit_rows(q, st.initial))
            a = (p.T @ a @ p).tocsr()
            x, y = st.x, st.y
            level += 1

    x, w, q = (np.concatenate(chunks) for chunks in (all_x, all_w, all_q))
    keys, inv, counts = np.unique(x.round(9), axis=0, return_inverse=True, return_counts=True)
    pooled = np.zeros((len(keys), 4, 4))
    base = np.zeros((len(keys), 4))
    np.add.at(pooled, inv, q)
    np.add.at(base, inv, w)
    base /= counts[:, None]
    offline_weights = fit_rows(pooled/counts[:, None, None], base)

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tx, tw, tq = (torch.tensor(z, dtype=torch.float32) for z in (x, w, q))
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 32),
                        nn.Tanh(), nn.Linear(32, 4))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    for _ in range(1000):
        ids = torch.randint(len(tx), (512,))
        prior = tw[ids]
        logits = 4 * torch.tanh(net(tx[ids])) + torch.log(prior.clamp(min=1e-20))
        predicted = torch.softmax(logits.masked_fill(prior == 0, -torch.inf), dim=1)
        # Direct smooth-error reproduction loss. No teacher coefficients or
        # held-out benchmark timings are used as neural targets.
        energy = torch.einsum('ni,nij,nj->n', predicted, tq[ids], predicted)
        loss = (energy + RIDGE * (predicted-prior).square().sum(dim=1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    params = {f'{prefix}{j}': v.detach().numpy() for j, layer in enumerate(net[::2])
              for prefix, v in [('w', layer.weight), ('b', layer.bias)]}
    np.savez(path, **params, table_x=keys, table_y=offline_weights)


def make_factory(mode, model_path):
    if mode == 'baseline':
        return None
    if mode in ('nearest', 'interpolated'):
        with np.load(model_path) as model:
            tree = cKDTree(model['table_x'])
            table = model['table_y']
    elif mode == 'ann':
        with np.load(model_path) as model:
            params = {k: model[k] for k in model if k[0] in 'wb'}
    elif mode not in ('bilinear', 'bootstrap'):
        raise ValueError(f'Unknown interpolation mode {mode!r}')

    def factory(d, role, matrix):
        if role != 'pressure':
            return None
        x, y = (np.unique(z) for z in d.pressure.doflocs)
        a = d.schur
        levels = []
        while True:
            level = len(levels)
            lvl = pyamg.MultilevelSolver.Level()
            lvl.A = matrix if level == 0 else a[1:, 1:].tocsr()
            levels.append(lvl)
            if a.shape[0] <= 25:
                break
            st = stencil(x, y, level)
            if mode == 'bootstrap':
                q = covariance(a, st, 971 + 83*d.config.cells + 19*level)
                w = fit_rows(q, st.initial)
            elif mode == 'nearest':
                _, i = tree.query(st.features)
                w = np.where(st.valid, table[i], 0)
            elif mode == 'interpolated':
                dist, i = tree.query(st.features, k=min(8, tree.n))
                coeff = 1 / np.maximum(dist, 1e-8)**2
                w = np.einsum('nk,nki->ni', coeff/coeff.sum(axis=1, keepdims=True), table[i])
                w = np.where(st.valid, w, 0)
            elif mode == 'ann':
                z = st.features.astype(np.float32)
                for i in (0, 1):
                    z = np.tanh(z @ params[f'w{i}'].T + params[f'b{i}'])
                w = st.initial * np.exp(4*np.tanh(z @ params['w2'].T + params['b2']))
            else:
                w = st.initial
            if mode in ('nearest', 'interpolated'):
                # All methods preserve exactly the bilinear topology, even if
                # nearest geometry in the table uses a different fine-node type.
                w = np.maximum(w, .0001*st.initial)
            p = st.assemble(w/w.sum(axis=1, keepdims=True))
            if p.nnz != int(st.valid.sum()) + len(st.coarse):
                raise RuntimeError('Interpolation changed the prescribed bilinear support')
            a = (p.T @ a @ p).tocsr()
            lvl.P = p[1:, 1:].tocsr()
            lvl.R = lvl.P.T.tocsr()
            x, y = st.x, st.y
        hierarchy = pyamg.MultilevelSolver(levels, coarse_solver='splu')
        smoother = ('gauss_seidel', {'sweep': 'symmetric'})
        pyamg.relaxation.smoothing.change_smoothers(hierarchy, smoother, smoother)
        return hierarchy.aspreconditioner(cycle='V')
    return factory

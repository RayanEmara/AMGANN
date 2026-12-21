"""Galerkin multigrid with locally learned pressure interpolation on tensor meshes."""
from dataclasses import dataclass

import numpy as np
import pyamg
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .fem import Config, Discretization


@dataclass
class Stencil:
    fine: np.ndarray
    coarse: np.ndarray
    neighbors: np.ndarray
    valid: np.ndarray
    initial: np.ndarray
    x: np.ndarray
    y: np.ndarray
    features: np.ndarray

    @classmethod
    def build(cls, x, y, level):
        def axis(nodes):
            kept = np.unique(np.r_[np.arange(0, len(nodes), 2), len(nodes)-1])
            cx = nodes[kept]
            i = np.clip(np.searchsorted(cx, nodes, side='right')-1, 0, len(cx)-2)
            h = cx[i+1] - cx[i]
            return kept, cx, i, (nodes-cx[i]) / h, h

        ix, cx, jx, fx, hx = axis(x)
        iy, cy, jy, fy, hy = axis(y)
        shape = len(x), len(y)
        coarse = (ix[:, None]*len(y) + iy).ravel()
        fine = np.setdiff1d(np.arange(np.prod(shape)), coarse, assume_unique=True)
        a, b = np.unravel_index(fine, shape)
        # 4x4 neighborhoods put both nearest coarse nodes plus one exterior
        # layer on each side of every fine interpolation point.
        offsets = np.arange(-1, 3)
        dx, dy = (t.ravel() for t in np.meshgrid(offsets, offsets, indexing='ij'))
        i = jx[a, None] + dx
        j = jy[b, None] + dy
        valid = (i >= 0) & (i < len(cx)) & (j >= 0) & (j < len(cy))
        neighbors = np.where(valid, i*len(cy)+j, 0)
        initial = (np.maximum(1 - abs(fx[a, None]-dx), 0)
                   * np.maximum(1 - abs(fy[b, None]-dy), 0))
        # Inputs are mesh geometry and hierarchy depth; the field and RHS do
        # not enter offline fitting or online interpolation.
        features = np.column_stack([fx[a], fy[b], np.log(hx[a]/hy[b]),
                                    np.minimum(a, 4)/4, np.minimum(len(x)-1-a, 4)/4,
                                    np.minimum(b, 4)/4, np.minimum(len(y)-1-b, 4)/4,
                                    np.full(len(a), min(level, 3)/3)])
        return cls(fine, coarse, neighbors, valid, initial, cx, cy, features)

    def assemble(self, w):
        rows = np.broadcast_to(self.fine[:, None], self.neighbors.shape)
        i = np.r_[self.coarse, rows[self.valid]]
        j = np.r_[np.arange(len(self.coarse)), self.neighbors[self.valid]]
        v = np.r_[np.ones(len(self.coarse)), w[self.valid]]
        p = csr_matrix((v, (i, j)), shape=(len(self.coarse)+len(self.fine), len(self.coarse)))
        p.eliminate_zeros()
        return p

    def project(self, corrections):
        corrections = np.where(self.valid, corrections, 0)
        mean = corrections.sum(axis=1, keepdims=True) / self.valid.sum(axis=1, keepdims=True)
        return self.initial + np.where(self.valid, corrections - mean, 0)


def minimized(matrix, stencil, sweeps=8):
    """Projected Jacobi steps minimize tr(P^T A P) within the local support."""
    w = stencil.initial.copy()
    diag = matrix.diagonal()
    # Gershgorin bound for the scaled SPD operator permits stable descent on
    # every projected row, including highly stretched Galerkin grids.
    bound = (np.asarray(abs(matrix).sum(axis=1)).ravel() / diag).max()
    step = (1.5 / bound) / diag[stencil.fine, None]
    rows = np.broadcast_to(stencil.fine[:, None], stencil.neighbors.shape).ravel()
    for _ in range(sweeps):
        grad = matrix @ stencil.assemble(w)
        g = np.asarray(grad[rows, stencil.neighbors.ravel()]).reshape(stencil.neighbors.shape)
        w = stencil.project(w - stencil.initial - step * g)
    return w


def train(path, settings, seed=153):
    import torch
    from torch import nn

    inputs, answers = [], []
    for cells, grading in settings:
        d = Discretization(Config(cells=cells, wall_grading=grading))
        x, y = (np.unique(v) for v in d.pressure.doflocs)
        a = d.schur
        level = 0
        while a.shape[0] > 25:
            st = Stencil.build(x, y, level)
            w = minimized(a, st)
            inputs.append(st.features)
            answers.append(w - st.initial)
            p = st.assemble(w)
            a = (p.T @ a @ p).tocsr()
            x, y = st.x, st.y
            level += 1

    x = np.concatenate(inputs)
    targets = np.concatenate(answers)
    # Average duplicate geometry examples and retain this table for a strong
    # non-neural interpolation control.
    unique, indices, counts = np.unique(x.round(9), axis=0, return_inverse=True, return_counts=True)
    entries = np.zeros((len(unique), targets.shape[1]))
    np.add.at(entries, indices, targets)
    entries /= counts[:, None]

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tx, ty = (torch.tensor(z, dtype=torch.float32) for z in (x, targets))
    model = nn.Sequential(nn.Linear(x.shape[1], 40), nn.Tanh(),
                          nn.Linear(40, 40), nn.Tanh(), nn.Linear(40, targets.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    for _ in range(750):
        batch = torch.randint(len(tx), (320,))
        loss = (model(tx[batch])-ty[batch]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    params = {f'{k}{i}': value.detach().numpy()
              for i, layer in enumerate(model[::2])
              for k, value in [('w', layer.weight), ('b', layer.bias)]}
    np.savez(path, **params, lookup_x=unique, lookup_y=entries)


def make_factory(mode, path, *, entries=16):
    if not 1 <= entries <= 16:
        raise ValueError('Require 1 <= entries <= 16')
    if mode == 'exact':
        return None
    if mode == 'lookup':
        with np.load(path) as store:
            tree, table = cKDTree(store['lookup_x']), store['lookup_y']
    elif mode == 'ann':
        with np.load(path) as store:
            params = {k: store[k] for k in store.files if k[0] in 'wb'}
    elif mode not in ('bilinear', 'minimized'):
        raise ValueError(f'Unknown geometric interpolation {mode!r}')

    def factory(d, role, matrix):
        if role == 'velocity':
            return None
        x, y = (np.unique(v) for v in d.pressure.doflocs)
        a = d.schur
        levels = []
        while True:
            lvl = pyamg.MultilevelSolver.Level()
            # Pressure node zero is always coarse with injected unit row. Thus
            # pinning the same index on every grid commutes with Galerkin
            # coarsening after removing its fine and coarse interpolation rows.
            lvl.A = matrix if not levels else a[1:, 1:].tocsr()
            levels.append(lvl)
            if a.shape[0] <= 25:
                break
            st = Stencil.build(x, y, len(levels)-1)
            if mode == 'bilinear':
                weights = st.initial
            elif mode == 'minimized':
                weights = minimized(a, st)
            elif mode == 'lookup':
                _, nearest = tree.query(st.features)
                weights = st.project(table[nearest])
            else:
                z = st.features.astype(np.float32)
                for j in (0, 1):
                    z = np.tanh(z @ params[f'w{j}'].T + params[f'b{j}'])
                weights = st.project(z @ params['w2'].T + params['b2'])
            if entries < 16 and mode != 'bilinear':
                strongest = np.argpartition(abs(weights), -entries, axis=1)[:, -entries:]
                kept = np.zeros_like(weights)
                np.put_along_axis(kept, strongest, np.take_along_axis(weights, strongest, axis=1), axis=1)
                total = kept.sum(axis=1, keepdims=True)
                weights = np.divide(kept, total, out=st.initial.copy(), where=abs(total) > 1e-7)
            p = st.assemble(weights)
            a = (p.T @ a @ p).tocsr()
            lvl.P = p[1:, 1:].tocsr()
            lvl.R = lvl.P.T.tocsr()
            x, y = st.x, st.y
        hierarchy = pyamg.MultilevelSolver(levels, coarse_solver='splu')
        smooth = ('gauss_seidel', {'sweep': 'symmetric'})
        pyamg.relaxation.smoothing.change_smoothers(hierarchy, smooth, smooth)
        return hierarchy.aspreconditioner(cycle='V')

    return factory

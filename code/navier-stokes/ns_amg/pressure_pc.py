"""Learn mesh-conditioned conductances for a sparse SPD pressure preconditioner."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix

from .fem import Config, Discretization


@dataclass
class CellEdges:
    vertices: np.ndarray
    base: np.ndarray
    features: np.ndarray

    @classmethod
    def from_mesh(cls, mesh):
        ll, ul, ur, lr = mesh.t
        h = mesh.p[0, lr] - mesh.p[0, ll]
        k = mesh.p[1, ul] - mesh.p[1, ll]
        if (np.any(h <= 0) or np.any(k <= 0)
                or not np.array_equal(mesh.p[0, ll], mesh.p[0, ul])
                or not np.array_equal(mesh.p[1, ll], mesh.p[1, lr])
                or not np.array_equal(mesh.p[0, lr], mesh.p[0, ur])
                or not np.array_equal(mesh.p[1, ul], mesh.p[1, ur])):
            raise ValueError("Pressure stencil requires axis-aligned rectangles")
        ratio = k / h
        # Bottom/top horizontal, left/right vertical, and the two diagonals.
        # Each interior axial edge receives one contribution from each incident cell.
        base = np.column_stack((0.5 * ratio, 0.5 * ratio, 0.5 / ratio, 0.5 / ratio,
                                np.minimum(ratio, 1 / ratio) / 6))
        features = np.column_stack((np.log(ratio), mesh.p[1, ll] == 0,
                                    mesh.p[1, ul] == 1, mesh.p[0, ll] == 0,
                                    mesh.p[0, lr] == 1))
        return cls(mesh.t, base, features)

    def build(self, factors):
        weights = self.base * factors
        if not np.isfinite(weights).all() or np.min(weights) < 0 or np.min(weights[:, :4]) <= 0:
            raise ValueError("Axial pressure conductances must be strictly positive")
        ll, ul, ur, lr = self.vertices
        starts = [ll, ul, ll, lr]
        ends = [lr, ur, ul, ur]
        values = [*weights[:, :4].T]
        if np.any(weights[:, 4]):
            starts.extend([ll, ul])
            ends.extend([ur, lr])
            values.extend([weights[:, 4], weights[:, 4]])
        i, j, w = np.concatenate(starts), np.concatenate(ends), np.concatenate(values)
        n = int(self.vertices.max()) + 1
        degree = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)
        vertices = np.arange(n)
        matrix = coo_matrix((np.concatenate([degree, -w, -w]),
                             (np.concatenate([vertices, i, j]), np.concatenate([vertices, j, i]))),
                            shape=(n, n)).tocsr()
        # All edge energies are nonnegative, axial edges connect the grid, and
        # fixing the same pressure vertex as CG removes the constant nullspace.
        return matrix[1:, 1:]

    def probe_features(self, field):
        ll, ul, ur, lr = field[self.vertices]
        return self.base * np.column_stack(((ll - lr)**2, (ul - ur)**2,
                                            (ll - ul)**2, (lr - ur)**2,
                                            (ll - ur)**2 + (ul - lr)**2))


def predict_factors(x, model):
    hidden = np.tanh(x @ model['w1'].T + model['b1'])
    return np.exp(3 * np.tanh(hidden @ model['w2'].T + model['b2']))


def pressure_factory(mode, model_path=None):
    if mode == 'exact':
        return None
    if mode in ('ann', 'constant'):
        with np.load(model_path, allow_pickle=False) as f:
            model = ({k: f[k] for k in ('w1', 'b1', 'w2', 'b2')} if mode == 'ann'
                     else {'constant': f['constant']})
    elif mode not in ('fv5', 'fv9'):
        raise ValueError(f'Unknown pressure preconditioner {mode!r}')

    def build(d, role, matrix):
        if role != 'pressure':
            return None
        edges = CellEdges.from_mesh(d.pressure.mesh)
        if mode == 'ann':
            factors = predict_factors(edges.features, model)
        elif mode == 'constant':
            factors = model['constant']
        elif mode == 'fv5':
            factors = np.array([1, 1, 1, 1, 0])
        else:
            # Include diagonal edges and retain the exact total energy for
            # every locally linear field, including stretched rectangles.
            factors = np.ones_like(edges.base)
            factors[:, :4] -= edges.base[:, 4:] / edges.base[:, :4]
        return edges.build(factors)
    return build


def training_probes(cells, grading, rng):
    """Use energy ratios on low, high, and boundary-localized training fields."""
    d = Discretization(Config(cells=cells, wall_grading=grading))
    edges = CellEdges.from_mesh(d.pressure.mesh)
    x, y = d.pressure.doflocs
    normalized = []
    for i in range(96):
        z = rng.normal(size=(cells + 1, cells + 1))
        z = gaussian_filter(z, (0, .6, 1.5, 3)[i % 4]).ravel()
        if i % 3:
            # Localize some probes near a random side, resolving the effect of
            # eliminated wall velocity DOFs on pressure Schur energies.
            side = (x, 1-x, y, 1-y)[rng.integers(4)]
            z *= np.exp(-rng.uniform(0.5, 2) * cells * side)
        z -= z[0]
        energy = z[1:] @ (d.pressure_matrix @ z[1:])
        normalized.append(edges.probe_features(z) / energy)
    return edges.features, np.stack(normalized)


def train(path, settings, seed=831):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = [(torch.tensor(x, dtype=torch.float64), torch.tensor(weights, dtype=torch.float64))
            for x, weights in (training_probes(c, g, rng) for c, g in settings)]
    net = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 5)).double()
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    constant = nn.Parameter(torch.zeros(5, dtype=torch.float64))
    opt = torch.optim.Adam([*net.parameters(), constant], lr=.015)
    for _ in range(240):
        losses = []
        for x, weights in data:
            factors = torch.exp(3 * torch.tanh(net(x)))
            const_factors = torch.exp(3 * torch.tanh(constant))
            for f in (factors, const_factors):
                ratios = (weights * f).sum(dim=(1, 2))
                losses.append(torch.log(ratios).square().mean())
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.savez(path, w1=net[0].weight.detach().numpy(), b1=net[0].bias.detach().numpy(),
             w2=net[-1].weight.detach().numpy(), b2=net[-1].bias.detach().numpy(),
             constant=torch.exp(3 * torch.tanh(constant)).detach().numpy())

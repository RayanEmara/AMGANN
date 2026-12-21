"""One coarse pressure solve to improve the starting vector of a stock fine AMG-CG solve."""
import numpy as np
from scipy.sparse import csr_matrix, kron
from scipy.sparse.linalg import splu


def prolongation(cells, order):
    """Q1 and four-point Lagrange transfers on nested logical grid lines."""
    if cells % 2 or cells < 6:
        raise ValueError('Require an even mesh with at least six cells')
    m = cells//2
    x = np.arange(cells+1)/2
    start = np.clip(np.floor(x).astype(int) - (order-1)//2, 0, m-order)
    jj = start[:, None]+np.arange(order+1)
    w = np.ones(jj.shape)
    for j in range(order+1):
        for k in range(order+1):
            if j != k:
                w[:,j] *= (x-jj[:,k])/(j-k)
    p = csr_matrix((w.ravel(), jj.ravel(), np.arange(0,w.size+1,order+1)), shape=(cells+1,m+1))
    p.eliminate_zeros()
    full = kron(p,p,format='csr')
    return full[1:,1:]


class CoarseGuess:
    def __init__(self, matrix, cells, high_order=False):
        self.a = matrix
        self.cells = cells
        self.p = prolongation(cells,1)
        self.r = self.p.T.tocsr()
        self.coarse = splu((self.r @ matrix @ self.p).tocsc())
        self.p3 = prolongation(cells,3) if high_order else None
        self.inv_diag = 1/matrix.diagonal()
        self.size = cells+1
        self.rowtype = ((np.arange(self.size)[:,None]%2)*2 +
                        (np.arange(self.size)[None,:]%2)).ravel()[1:]

    def coarse_solve(self, rhs, guess):
        residual = rhs if guess is None else rhs-self.a@guess
        return residual, self.coarse.solve(self.r@residual)

    def features(self, residual, coarse, base):
        z = self.inv_diag*(residual-self.a@base)
        # Pinned vectors are differences from vertex zero. First differences
        # and cubic minus linear transfers are independent of pressure origin.
        zz = np.pad(np.r_[0.,z].reshape(self.size,self.size),1,mode='edge')
        pp = np.pad(np.r_[0.,base].reshape(self.size,self.size),1,mode='edge')
        def shifted(u,i,j):
            return u[1+i:1+i+self.size,1+j:1+j+self.size].ravel()[1:]
        values = [self.p3@coarse-base]
        for i in (-1,0,1):
            for j in (-1,0,1):
                values.append(shifted(zz,i,j))
        for i,j in ((1,0),(-1,0),(0,1),(0,-1)):
            values.append(shifted(pp,i,j)-base)
        x = np.column_stack(values)
        scale = max(float(np.sqrt(np.mean(x*x))), 1e-30)
        return x/scale, scale


def fit(records, path):
    """Train separate row types directly on converged numerical pressure differences."""
    import torch
    from torch import nn
    torch.manual_seed(129)
    torch.set_num_threads(1)
    arrays = {}
    for kind in range(4):
        x = np.concatenate([xx[kk == kind] for xx, yy, kk in records])
        y = np.concatenate([yy[kk == kind] for xx, yy, kk in records])
        # Every training RHS is scaled by its own stencil magnitude, giving
        # startup and later small pressure updates comparable representation.
        gram = x.T @ x/len(x)
        beta = np.linalg.solve(gram+1e-6*np.eye(x.shape[1]), x.T@y/len(x))
        arrays[f'linear{kind}'] = beta
        tx = torch.from_numpy(x.astype(np.float32))
        ty = torch.from_numpy((y-x@beta).astype(np.float32))
        # Odd response and no bias ensure zero correction for zero inputs.
        model = nn.Sequential(nn.Linear(x.shape[1],12,bias=False), nn.Tanh(), nn.Linear(12,1,bias=False))
        opt = torch.optim.Adam(model.parameters(),lr=.003)
        for _ in range(450):
            ids = torch.randint(len(tx),(512,))
            loss = nn.functional.smooth_l1_loss(model(tx[ids]).flatten(),ty[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        arrays[f'w1_{kind}'] = model[0].weight.detach().numpy()
        arrays[f'w2_{kind}'] = model[2].weight.detach().numpy().ravel()
    np.savez(path,**arrays)


def local_correction(x, scale, kinds, weights, neural):
    out = np.empty(len(x))
    for k in range(4):
        mask = kinds == k
        xx = x[mask]
        values = xx @ weights[f'linear{k}']
        if neural:
            values += np.tanh(xx @ weights[f'w1_{k}'].T) @ weights[f'w2_{k}']
        out[mask] = values
    return scale*out

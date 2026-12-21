"""Small training-grid condition-number oracle before fitting warped-grid transfers.

Each free row can choose its own mixed interpolation moment. This deliberately
overfits the training matrix and supplies a screening diagnostic, not a bound
on all possible test runtimes or a deployable neural policy.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigvalsh
from scipy.sparse import eye

from ns_amg.fem import Config, Discretization
from ns_amg.pipeline import new_directory, write_json
from ns_amg.warped_mesh import warped_mesh
from ns_amg.warped_transfer import corrected_inverse, coordinates, logical_inverse, transfer

TRAIN = [(6, .45), (8, .80), (10, .80)]
# Frozen test design if the optimistic development screen merits progression.
TEST = [(41, .30), (41, .72), (63, .30), (63, .72)]
STEPS = 80


def local_metric_shear(mesh, cells):
    px, py = (z.reshape(cells+1, cells+1) for z in mesh.p)
    a, b = np.gradient(px, 1/cells)
    c, d = np.gradient(py, 1/cells)
    # Off-diagonal of det(J) J^-1 J^-T, positive scaling suppressed.
    return (-(a*c+b*d)).ravel()


def condition(a_chol, matrix):
    spectrum = eigvalsh(a_chol.T @ matrix @ a_chol)
    return float(spectrum[-1]/spectrum[0])


def screen(cells, strength, iterations=STEPS):
    import torch
    torch.set_num_threads(1)
    mesh, _ = warped_mesh(cells, strength)
    d = Discretization(Config(cells=cells), mesh=mesh)
    a = d.pressure_matrix
    ref = logical_inverse(cells)
    eye_dense = np.eye(a.shape[0])
    chol = cholesky(a.toarray(), lower=True)
    c, w, lo, hi = coordinates(d)
    metric = local_metric_shear(mesh, cells)
    modes = {'logical-smoothed': eye(a.shape[0], format='csr'),
             'bilinear': transfer(c, w, lo, hi, 0.),
             'tri-positive': transfer(c, w, lo, hi, 1.),
             'tri-negative': transfer(c, w, lo, hi, -1.),
             'metric-positive': transfer(c, w, lo, hi, np.sign(metric)),
             'metric-negative': transfer(c, w, lo, hi, -np.sign(metric))}
    metrics = {'logical': condition(chol, ref @ eye_dense)}
    for name, p in modes.items():
        m = corrected_inverse(a, ref, p)
        metrics[name] = condition(chol, m @ eye_dense)

    # Dense algebra at <=10 cells. Differentiate the *actual* extremal
    # eigenvalues of the SPD preconditioned pressure matrix, giving every row
    # its own unconstrained parameter inside the admissible four-node stencil.
    def tensor(arr):
        return torch.tensor(arr, dtype=torch.float64)
    diag = a.diagonal()
    bound = np.max(np.asarray(abs(a).sum(axis=1)).ravel()/diag)
    h = np.diag(1/(bound*diag))
    mat = a.toarray()
    base = tensor(chol.T @ (2*h-h@mat@h) @ chol)
    left = tensor(chol.T @ (eye_dense-h@mat))
    right = tensor(cholesky(ref @ eye_dense, lower=True))
    p0 = tensor(modes['bilinear'].toarray())
    # Mixed moment offsets are linear before applying positive bounds.
    from scipy.sparse import csr_matrix
    delta_pattern = csr_matrix((np.tile([1., -1., -1., 1.], len(w)), c.ravel(),
                                 np.arange(0, 4*len(w)+1, 4)), shape=(len(w), len(w)))[1:, 1:]
    derivative = tensor(delta_pattern.toarray()) @ right
    static = p0 @ right
    lo, hi = tensor(lo[1:]), tensor(hi[1:])
    best = metrics['bilinear']
    for initial in (0., .8, -.8):
        alpha = torch.nn.Parameter(torch.full_like(lo, initial))
        opt = torch.optim.Adam([alpha], lr=.12)
        for _ in range(iterations):
            # Uniform in the entire admissible interval. Any physical affine
            # field is reproduced, even at the bounds.
            delta = lo+(hi-lo)*torch.sigmoid(alpha)
            term = left @ (static+delta[:, None]*derivative)
            spectrum = torch.linalg.eigvalsh(base+term@term.T)
            ratio = spectrum[-1]/spectrum[0]
            best = min(best, float(ratio.detach()))
            opt.zero_grad()
            ratio.log().backward()
            opt.step()
    return {'controls': metrics, 'best_training_rowwise_fit': best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = new_directory(args.out)
    write_json(out/'design.json', {'train': TRAIN, 'proposed_heldout_cases': TEST,
               'optimizer_steps': STEPS, 'initial_logits': [0., .8, -.8],
               'score': 'Condition number of the original pinned pressure matrix preconditioned by each SPD cycle.',
               'gate': 'Only fit a transferable model if the rowwise development oracle improves sqrt(kappa) '
                       'by at least 10% on average over the strongest cheap same-stage controls. '
                       'This is a heuristic sensitivity screen, not a mathematical bound on runtime.'})
    for cells, strength in TRAIN:
        result = screen(cells, strength)
        write_json(out/f'train-{cells}-s{strength:g}.json', result)
        print(cells, strength, result, flush=True)


if __name__ == '__main__':
    main()

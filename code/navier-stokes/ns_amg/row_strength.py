"""Row-adaptive classical strength, keeping stock Ruge–Stüben splitting and interpolation."""
import numpy as np
from pyamg.classical import split
from pyamg.classical.interpolate import classical_interpolation
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.smoothing import change_smoothers
from pyamg.util.utils import scale_rows_by_largest_entry
from scipy.sparse import csr_array, csr_matrix


def graph(a):
    rows = np.repeat(np.arange(a.shape[0], dtype=a.indices.dtype), np.diff(a.indptr))
    diag = rows == a.indices
    offdiag = np.where(diag, 0., np.abs(a.data))
    # All SPD rows include a strictly positive diagonal.
    peaks = np.maximum.reduceat(offdiag, a.indptr[:-1])
    totals = np.add.reduceat(offdiag, a.indptr[:-1])
    positive = np.add.reduceat(np.where(a.data > 0, offdiag, 0.), a.indptr[:-1])
    effective_count = totals / np.maximum(peaks, 1e-30)
    strength_ratio = totals / np.maximum(abs(a.diagonal()), 1e-30)
    x = np.stack((np.clip((effective_count-4)/4, -1, 1),
                  np.clip(np.log2(np.maximum(strength_ratio, 1e-30))/3, -1, 1),
                  2*positive / np.maximum(totals, 1e-30)-1), axis=1)
    return rows, diag, peaks, x


def strength(a, rows, diag, peaks, thresholds):
    # Filters the original entries before using the stock PyAMG normalizer.
    keep = diag | (np.abs(a.data) >= (thresholds*peaks)[rows])
    s = csr_array((np.where(keep, np.abs(a.data), 0.), a.indices.copy(), a.indptr.copy()),
                  shape=a.shape)
    s.eliminate_zeros()
    s = scale_rows_by_largest_entry(s)
    s.eliminate_zeros()
    return s


def hierarchy(matrix, policy, *, inspect=False):
    a = csr_matrix(matrix, dtype=np.float64)
    a.sort_indices()
    levels = [MultilevelSolver.Level()]
    levels[0].A = a
    while len(levels) < 30 and a.shape[0] > 10:
        rows, diag, peaks, x = graph(a)
        t = policy(x)
        s = strength(a, rows, diag, peaks, t)
        partition = split.RS(s, second_pass=False)
        if np.all(partition == partition[0]):
            break
        p = classical_interpolation(a, s, partition)
        lvl = levels[-1]
        if inspect:
            lvl.C = s
        lvl.splitting = partition.astype(bool)
        lvl.P = p
        lvl.R = p.T.tocsr()
        a = lvl.R @ a @ p
        levels.append(MultilevelSolver.Level())
        levels[-1].A = a
    result = MultilevelSolver(levels)
    smoother = ('gauss_seidel', {'sweep': 'symmetric'})
    change_smoothers(result, smoother, smoother)
    return result


def policy(spec):
    if spec['type'] == 'scalar':
        return lambda x: np.full(len(x), spec['theta'])
    if spec['type'] == 'stump':
        return lambda x: np.where(x[:, spec['column']] < spec['cut'], spec['low'], spec['high'])
    if spec['type'] == 'linear':
        w = np.asarray(spec['weights'])
        return lambda x: np.clip(spec['bias'] + x@w, .025, .9)
    if spec['type'] == 'nn':
        w1, b1, w2 = (np.asarray(spec[k]) for k in ('w1', 'b1', 'w2'))
        return lambda x: np.clip(spec['bias']+np.tanh(x@w1.T + b1)@w2, .025, .9)
    raise ValueError(f"Unknown row policy {spec['type']!r}")

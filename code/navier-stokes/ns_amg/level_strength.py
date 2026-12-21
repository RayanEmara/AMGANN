"""Level-dependent strong-connection thresholds for the PyAMG Ruge–Stüben cycle."""
import numpy as np
from pyamg.classical.classical import _extend_hierarchy
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.smoothing import change_smoothers
from scipy.sparse import csr_matrix


SCALARS = (.025, .1, .3, .5, .7, .9)
COARSE = {.025: .3, .1: .3, .3: .025, .5: .1}
ACTIONS = tuple((theta, 0) for theta in SCALARS) + tuple(
    (theta, code) for theta in COARSE for code in (1, 2))


def level_theta(fine, continuation, matrix):
    if continuation == 0:
        return fine
    if continuation == 1:
        return COARSE[fine]
    if continuation == 2:
        # A dense coarse stencil has more potential strong neighbors per row.
        count = matrix.nnz / matrix.shape[0]
        return .025 if count < 8 else (.3 if count < 14 else .65)
    raise ValueError(f"Unknown coarse-threshold schedule: {continuation}")


def rs_hierarchy(matrix, fine, continuation, *, choose_coarse=None):
    """Use PyAMG's actual RS extension, defaults, smoothers, and coarse solver.

    The public constructor takes one fixed strength argument. Its internal
    extension routine accepts this argument independently at every level.
    """
    a = csr_matrix(matrix, dtype=np.float64)
    a.sort_indices()
    levels = [MultilevelSolver.Level()]
    levels[0].A = a
    thresholds = []
    while len(levels) < 30 and levels[-1].A.shape[0] > 10:
        current = levels[-1].A
        if len(levels) == 2 and choose_coarse is not None and fine in COARSE:
            continuation = choose_coarse(current, fine)
        theta = fine if len(levels) == 1 else level_theta(fine, continuation, current)
        thresholds.append(theta)
        if _extend_hierarchy(levels, ("classical", {"theta": theta}), ("RS", {"second_pass": False}),
                             "classical", False):
            break
    hierarchy = MultilevelSolver(levels)
    smoother = ("gauss_seidel", {"sweep": "symmetric"})
    change_smoothers(hierarchy, smoother, smoother)
    return hierarchy, thresholds, continuation

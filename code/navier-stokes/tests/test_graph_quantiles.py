import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from pyamg.strength import classical_strength_of_connection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from benchmark_graph_quantiles import BINS, NOLD, graph_thresholds


def test_stock_strength_for_both_signs_and_gap_choices():
    a = np.array([[6., 2., -.4, -.2], [-2., 8., 1., .05],
                  [-.4, 1., 7., -.32], [-.2, .05, -.32, 4.]])
    matrix = csr_matrix(a)
    slots = graph_thresholds(matrix)
    assert len(slots) == NOLD + 11
    assert np.all((slots > 0) & (slots < 1))
    # Actual compiled/default 'abs' strength keeps a strongest positive edge.
    mag = np.abs(a)
    np.fill_diagonal(mag, 0.)
    ratios = mag / mag.max(axis=1, keepdims=True)
    for theta in slots:
        actual = classical_strength_of_connection(matrix, theta=theta).toarray()
        np.fill_diagonal(actual, 0.)
        np.testing.assert_array_equal(actual != 0, ratios >= theta)
    for theta in slots[NOLD:]:
        assert (np.abs(ratios[ratios > 0] - theta) > 1e-12).all()
    assert sum(slots[NOLD:] < .1) == 6


def test_empty_breakpoint_intervals_still_get_interior_scalars():
    matrix = csr_matrix([[2., -1.], [1., 3.]])
    slots = graph_thresholds(matrix)[NOLD:]
    assert len(np.unique(slots)) == 11
    assert all(np.any((slots > lo) & (slots < hi)) for lo, hi in BINS)

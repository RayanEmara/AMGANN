import numpy as np
import pytest

pytest.importorskip("pyamg")

from ns_amg.fem import Config, Discretization
from ns_amg.geometric_pressure import Stencil, make_factory, minimized


def test_interpolation_preserves_constants_and_reduces_schur_energy():
    d = Discretization(Config(cells=11, wall_grading=1.5))
    x, y = (np.unique(v) for v in d.pressure.doflocs)
    st = Stencil.build(x, y, 0)
    before = st.assemble(st.initial)
    after = st.assemble(minimized(d.schur, st))
    np.testing.assert_allclose(after.sum(axis=1), 1., rtol=0, atol=1e-12)
    np.testing.assert_array_equal(after[st.coarse].toarray(), np.eye(len(st.coarse)))
    assert (after.T @ d.schur @ after).diagonal().sum() < (before.T @ d.schur @ before).diagonal().sum()
    p = after[1:, 1:]
    np.testing.assert_allclose((after.T @ d.schur @ after)[1:, 1:].toarray(),
                               (p.T @ d.pressure_matrix @ p).toarray(), atol=1e-13)


@pytest.mark.parametrize('mode', ['bilinear', 'ann', 'minimized'])
def test_pinned_geometric_cycle_is_symmetric_positive_definite(tmp_path, mode):
    d = Discretization(Config(cells=7, wall_grading=1.6))
    path = tmp_path / 'prolongation.npz'
    rng = np.random.default_rng(51)
    if mode == 'ann':
        params = {}
        for i, (nin, nout) in enumerate([(8, 5), (5, 5), (5, 16)]):
            params[f'w{i}'] = rng.normal(0, .1, size=(nout, nin)).astype(np.float32)
            params[f'b{i}'] = np.zeros(nout, dtype=np.float32)
        np.savez(path, **params)
    m = make_factory(mode, path, entries=4)(d, 'pressure', d.pressure_matrix)
    dense = m @ np.eye(m.shape[0])
    np.testing.assert_allclose(dense, dense.T, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(dense).min() > 0.

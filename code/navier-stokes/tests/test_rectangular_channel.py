from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def channel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    import benchmark_rectangular_channel

    return benchmark_rectangular_channel


def test_periodic_identification_no_slip_and_pressure_mass(channel):
    n, length = 8, 4
    d = channel.Channel(channel.Config(cells=n), length)
    assert d.predictor.shape == (2 * n * (2 * n - 1),) * 2
    assert d.pressure_matrix.shape == (n * (n + 1) - 1,) * 2
    assert d.pressure_weights.sum() == pytest.approx(length)
    for basis, prolong, wall in ((d.velocity, d.pv, True), (d.pressure, d.pp, False)):
        x, y = basis.doflocs
        values = prolong @ np.random.default_rng(1).normal(size=prolong.shape[1])
        left = np.flatnonzero(x == 0)
        right = np.flatnonzero(x == length)
        np.testing.assert_array_equal(values[left[np.argsort(y[left])]], values[right[np.argsort(y[right])]])
        if wall:
            np.testing.assert_array_equal(values[(y == 0) | (y == 1)], 0)


def test_elongated_manufactured_flow_and_body_force(channel):
    p = np.array([1.73, 0.32])
    length, t, nu = 4.0, 0.1, 0.08
    wave = (2 / length, 1)

    def sol(x, t):
        return np.array(channel.exact(x, t, *wave))

    v = sol(p, t)
    np.testing.assert_allclose(sol(p + [length, 0], t), v, atol=1e-13)
    for y in (0, 1):
        np.testing.assert_allclose(sol([p[0], y], t)[:2], 0, atol=1e-13)
    h = 1e-4
    diff = [(sol(p + axis * h, t) - sol(p - axis * h, t)) / (2 * h) for axis in np.eye(2)]
    assert abs(diff[0][0] + diff[1][1]) < 1e-6
    lap = sum((sol(p + axis * h, t) + sol(p - axis * h, t) - 2 * v)[:2] / h**2 for axis in np.eye(2))
    vt = (sol(p, t + h) - sol(p, t - h))[:2] / (2 * h)
    force = vt + v[0] * diff[0][:2] + v[1] * diff[1][:2] - nu * lap + [diff[0][2], diff[1][2]]
    np.testing.assert_allclose(force, channel.forcing(p, t, nu, *wave), atol=2e-6)


def test_frozen_channel_training_and_holdouts_are_mesh_disjoint(channel):
    design = channel.design()
    train, test = design["train"], design["heldout"]
    assert len(train) == 48 and len(test) == 16
    assert {c["cfg"]["cells"] for c in train}.isdisjoint(c["cfg"]["cells"] for c in test)
    assert {c["length"] for c in train} == {1, 2, 4}
    assert all(c["cfg"]["warm_start"] and c["cfg"]["rtol"] == 1e-9 for c in train + test)

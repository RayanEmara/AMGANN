from pathlib import Path

import numpy as np

from ns_amg.fem import Config
from ns_amg.lid_cavity import Cavity, lid_amplitude, simulate_cavity


def test_moving_lid_matches_mixed_projection_and_enforces_flux(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    from validate_lid_cavity import difference, reference

    cfg = Config(cells=8, steps=8, dt=.004, viscosity=.05, warm_start=True)
    ramp = .024
    ref, mv, mp = reference(cfg, ramp)
    report, fields, _ = simulate_cavity(cfg, ramp)
    assert max(difference(fields, ref, mv, mp).values()) < 1e-8
    mesh = Cavity(cfg)
    np.testing.assert_array_equal(fields["u"][mesh.boundary], mesh.lid[mesh.boundary])
    np.testing.assert_array_equal(fields["v"][mesh.boundary], 0.)
    assert np.linalg.norm(mesh.lid_divergence) > 0
    assert abs(mesh.lid_divergence.sum()) < 1e-14
    assert max(r["weak_divergence"] for r in report["diagnostics"]) < 1e-9
    assert max(r["relative_full_residual"] for r in report["diagnostics"]) < 1e-8
    assert report["linear"]["velocity"]["solves"] == 2*cfg.steps
    assert report["linear"]["pressure"]["solves"] == cfg.steps
    np.testing.assert_allclose(lid_amplitude(np.array([0., ramp/2., ramp, 2*ramp]), ramp),
                               [0., .5, 1., 1.])

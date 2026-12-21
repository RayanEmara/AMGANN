from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from ns_amg.fem import Config
from ns_amg.lid_cavity import lid_amplitude
from screen_lid_temporal import coefficients, run, verify


def test_lid_enrichment_is_causal_and_preserves_lower_polynomials():
    step, duration = 7, 18
    stencils = coefficients(step, duration)
    s = -np.arange(stencils.shape[1])
    for degree in range(4):
        np.testing.assert_allclose(stencils[3] @ s**degree, 1., atol=1e-10)
    past = lid_amplitude(step-1+s, duration)
    np.testing.assert_allclose(stencils[3] @ past, lid_amplitude(step, duration), atol=1e-12)


def test_full_history_keeps_original_lid_fields_and_tensor_pressure():
    case = (Config(cells=6, viscosity=.05, dt=.002, steps=8, warm_start=True), .01)
    base, field, _ = run(case, "original")
    rec, got, _ = run(case, "full_history")
    verify(rec, got, base, field)
    assert rec["linear"]["pressure"]["method"] == "direct-tensor"
    assert rec["linear"]["velocity"]["theta"] == .5

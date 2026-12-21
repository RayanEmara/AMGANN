from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from audit_retrained_velocity import FullResidualLS
from benchmark_retrained_device import orders, protocol
from ns_amg.structured import StructuredDiscretization
from train_large_velocity import ARMS, Collector, bucket, cfg, design


def test_collected_energy_matches_actual_full_residual():
    mesh = StructuredDiscretization(cfg(10, .5))
    matrix = mesh.predictor
    rhs = np.random.default_rng(401).normal(size=matrix.shape[0])
    collector = Collector()
    collector.bind(mesh, "velocity", matrix)
    assert collector.predict("u", rhs) is None
    _, gram, target, prior, _ = collector.examples[0]
    ridge = 1e-8 * max(1., np.trace(gram))
    weights = np.linalg.solve(gram + ridge * np.eye(3), target + ridge * prior)
    predicted_energy = 1 + weights @ (gram @ weights - 2 * target)

    solver = FullResidualLS()
    solver.bind(mesh, "velocity", matrix)
    correction = solver.predict("u", rhs)
    actual = np.linalg.norm(rhs - matrix @ correction) / np.linalg.norm(rhs)
    # Cancellation near a perfect correction is at machine precision in
    # squared-residual coordinates, before taking a square root.
    np.testing.assert_allclose(actual**2, predicted_energy, rtol=1e-7, atol=5e-15)


def test_reserved_cases_and_schedule_match_training_design():
    assert protocol()["cases"] == design()["reserved"]
    assert [bucket(s) for s in (1, 2, 3, 4, 5, 8, 9, 16, 17, 24)] == [
        0, 1, 2, 2, 3, 3, 4, 4, 5, 5,
    ]
    sequence = orders(84910, 0)
    assert all(set(group) == set(ARMS) for group in zip(*sequence))
    assert len({pair for row in sequence for pair in zip(row, row[1:])}) == 30

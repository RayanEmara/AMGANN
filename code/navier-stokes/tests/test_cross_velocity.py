from pathlib import Path
import sys

import numpy as np
from scipy.sparse import diags

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from screen_cross_velocity import PairWarmStart


def test_only_a_completed_current_u_can_correct_first_v():
    matrix = diags([2., 3., 5., 7.]).tocsr()
    u = np.array([.5, -.8, .3, 2.])
    rhs = matrix @ u
    for mode in ("own", "lagged", "current"):
        policy = PairWarmStart(mode)
        policy.bind(None, "velocity", matrix)
        assert policy.predict("u", rhs) is None
        assert policy.current_u is None
        policy.observe("u", rhs, u)
        predicted = policy.predict("v", 2 * rhs)
        if mode == "current":
            np.testing.assert_allclose(predicted, 2 * u)
        else:
            assert predicted is None
        assert not policy.previous_pairs
        policy.observe("v", 2 * rhs, 2 * u)
        assert policy.current_u is None
        assert len(policy.previous_pairs) == int(mode != "own")

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from screen_joint_threshold_wall import additive, best, geometry_choices


def test_additive_projection_preserves_independent_solver_costs():
    v, p = np.array([.1,.4,.8,.6]), np.array([1.,.4,.2,.3])
    surfaces = np.stack([20. + v[:,None] + p[None,:], 50.+ 2*v[:,None] + 3*p[None,:]])
    np.testing.assert_allclose(additive(surfaces), surfaces)
    assert best(additive(surfaces[0])) == best(surfaces[1]) == (0,2)
    x = np.array([[1.,4.],[2.,3.]])
    assert all(pair == (0,2) for pair in geometry_choices(x,surfaces,np.array([1.5,3.5])).values())


def test_joint_selector_can_detect_interaction_when_it_exists():
    surface = np.ones((4,4))
    surface[0,:] = .9
    surface[:,0] = .9
    surface[3,3] = .75
    assert best(surface) == (3,3)
    assert best(additive(surface)) == (0,0)

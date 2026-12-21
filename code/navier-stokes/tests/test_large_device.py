from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cluster"))
import benchmark_large_device as study
from ns_amg.fem import Config, exact


def test_cases_are_large_disjoint_and_below_cfl_limit():
    cases=study.protocol()["cases"]
    assert {(x["cells"],x["viscosity"]) for x in cases}=={(n,v) for n in (256,384) for v in (.035,.25)}
    for raw in cases:
        c=Config(**raw)
        assert (c.x_waves,c.y_waves,c.warm_start,c.steps,c.dt,c.rtol)==(1,1,True,24,.00007,1e-9)
        # Exact field sampled at velocity extrema; live job additionally
        # enforces the solver's numerical CFL at every actual time step.
        u,v,_=exact(np.array([[.5,.25],[.25,.5]]),0.)
        np.testing.assert_allclose([abs(u).max(),abs(v).max()],np.pi)
        assert 4*np.pi*c.cells*c.dt<.5


def test_primary_and_confirmation_rounds_are_balanced():
    for seed in (study.SEED,study.SEED+1):
        rows=study.orders(seed,1)
        assert all(set(column)==set(study.ARMS) for column in zip(*rows))
        assert len({(a,b) for row in rows for a,b in zip(row,row[1:])})==30
    assert study.orders(study.SEED,1)!=study.orders(study.SEED+1,1)


def test_checkpoint_detects_changes(tmp_path):
    p=tmp_path/"round.json"
    study.checkpoint(p,{"seconds":1})
    assert study.read_checkpoint(p)=={"seconds":1}
    p.write_text(p.read_text().replace('"seconds": 1','"seconds": 2'))
    with pytest.raises(ValueError,match="Damaged"):
        study.read_checkpoint(p)

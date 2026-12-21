from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cluster"))
from benchmark_hierarchy_followup import ANCHOR, HASHES, MODES, choice, freeze, protocol
from benchmark_graded import settings


def test_frozen_followup_design_and_williams_balance():
    cases=protocol()["cases"]
    assert len(cases)==7
    anchor=cases[0]["config"]
    assert (anchor["cells"],anchor["wall_grading"],anchor["viscosity"],anchor["steps"])==(208,1,.05,24)
    fresh=[r["config"] for r in cases[1:]]
    assert {(c["cells"],c["wall_grading"]) for c in fresh}=={(n,g) for n in (184,232) for g in (0,1,2)}
    assert Counter(c["viscosity"] for c in fresh)=={.035:3,.12:3}
    assert Counter(c["steps"] for c in fresh)=={16:3,32:3}
    for case in cases:
        assert all(set(column)==set(MODES) for column in zip(*case["orders"]))
        transitions=[(a,b) for row in case["orders"] for a,b in zip(row,row[1:])]
        assert len(set(transitions))==len(transitions)==30


def test_fixed_pair_and_four_neighbor_mean():
    cfg=settings(184,1,.035,16)
    model={"velocity_x":np.zeros((5,5)),"velocity_scale":np.ones(5),
           "velocity_cost":np.array([[1.,.1], [1.,.2], [1.,.3], [1.,.4], [0.,1e6]])}
    assert choice("knn",cfg,"velocity",{},model)==1
    assert choice("anchor_pair",cfg,"pressure",{},None)==ANCHOR["pressure"]
    assert choice("fixed",cfg,"pressure",{},None)==0


def test_source_tampering_refused_before_evaluation(tmp_path):
    source=tmp_path/"source"
    source.mkdir()
    for name in HASHES:
        (source/name).write_bytes(b"wrong source")
    with pytest.raises(ValueError,match="does not match preregistration"):
        freeze(source,tmp_path)

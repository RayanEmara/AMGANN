from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
from screen_flow_thresholds import ACTIONS, BASE, WAVES, cases, forcing_error, inputs, repeat_oracle


def test_operator_features_fixed_across_resolved_waveforms():
    configs = cases((32,), (.25,), WAVES)
    assert np.unique([inputs(c, False) for c in configs], axis=0).shape == (1, 2)
    assert np.unique([inputs(c, True) for c in configs], axis=0).shape == (4, 4)
    assert max(forcing_error(c) for c in configs) < 2e-6


def test_repeat_oracle_scores_in_an_independent_block():
    cfg = cases((32,), (.25,), WAVES[:1])[0]
    records = []
    for c in (cfg, replace(cfg, x_waves=4)):
        blocks = []
        for rep in range(4):
            # Each pair of timing blocks has a different spurious winner.
            # The per-wave repeat-out estimate must pay the held-out cost.
            cheap = 0 if rep < 2 else 1
            times = [1. if i == cheap else 2. if i == BASE else 3. for i in range(len(ACTIONS))]
            blocks.append([dict(action=i, seconds=v) for i,v in enumerate(times)])
        records.append(dict(config=vars(c), rounds=blocks))
    score = repeat_oracle(records)["wall_ratio"]
    assert score["per_flow"] == 1.5
    assert score["optimistic"] == .5

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cluster"))
import benchmark_large_hybrid as study


def test_same_physical_cases_as_original_with_balanced_reverse_pairs():
    assert study.protocol()["cases"] == study.large.protocol()["cases"]
    assert len(set(study.ARMS)) == 8
    for seed in (study.SEED,study.SEED+1):
        all_cases = study.orders(seed)
        assert len(all_cases) == 4
        for rounds in all_cases:
            assert len({tuple(order) for order in rounds}) == 4
            assert rounds[0] == rounds[3][::-1]
            assert rounds[1] == rounds[2][::-1]
            assert all(set(r) == set(study.ARMS) for r in rounds)
        for position in range(len(study.ARMS)):
            assert Counter(r[position] for case in all_cases for r in case) == dict.fromkeys(study.ARMS,2)


def test_summary_uses_median_of_paired_ratios_and_separates_pressure():
    cases = []
    # Baseline and ANN have equal medians but a different median paired ratio.
    stock = [1.,4.,6.,10.]
    neural = [1.,8.,2.,9.]
    for cfg in study.protocol(True)["cases"]:
        rounds = []
        for s,n in zip(stock,neural):
            arms = {a: {"seconds": n if a=="device_ann" else s if a=="fixed" else s/2.,
                        "velocity_action_index": 1 if a=="sampled_knn" else 0} for a in study.ARMS}
            rounds.append({"runs": arms})
        cases.append({"config": cfg, "readiness": rounds[0], "rounds": rounds})
    report = study.summarize(cases,"local",True)
    assert report["geomean_paired_over_stock"]["tensor"] == .5
    np.testing.assert_allclose(report["ann_geomean_paired_over_controls"]["fixed"],
                               np.median(np.array(neural)/stock))
    assert report["neural_criterion_met"] is None

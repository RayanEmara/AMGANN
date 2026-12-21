"""Compare paired wall times for the same frozen threshold model in two GPU allocations."""
import argparse
from pathlib import Path

import numpy as np

from benchmark_warped_gpu import check_rounds, digest, protocol, read_checkpoint, read_json
from benchmark_warped_thresholds import MODES, ROLES, balanced_orders, save


def read_allocation(directory, design):
    run = read_json(directory / "run.json")
    frozen = digest(read_json(directory / "frozen.json"))
    expected_seed = design["confirmation_seed"] if run["operation"] == "confirm" else design["evaluation_seed"]
    if (read_json(directory / "design.json")["protocol"] != design
            or run["evaluation_seed"] != expected_seed):
        raise ValueError("Unexpected protocol or ordering seed")
    times, decisions = [], []
    for i, case in enumerate(design["test"]):
        record = read_checkpoint(directory / f"test-{i:03}.json", {
            "design": digest(design), "kind": "evaluation", "case": case,
            "frozen": frozen, "evaluation_seed": expected_seed,
        })
        rounds = record["rounds"]
        orders = balanced_orders(np.random.default_rng([expected_seed, i]))
        check_rounds(rounds, orders, "petsc-cuda")
        if len(rounds) != len(orders) or any(r["allocation"] != run["allocation"] for r in rounds):
            raise ValueError("Expected ten complete paired rounds in the designated allocation")
        case_choices = []
        for round_ in rounds:
            if any("failure" in r for r in round_["runs"].values()):
                raise ValueError("Failed arms invalidate the pooled comparison")
            case_choices.append([[round_["runs"][arm]["linear"][role]["theta"] for role in ROLES]
                                 for arm in MODES])
        if any(d != case_choices[0] for d in case_choices):
            raise ValueError("A frozen policy changed within a case")
        decisions.append(case_choices[0])
        times.append([[r["runs"][arm]["seconds"] for arm in MODES] for r in rounds])
    return run, frozen, np.array(times), np.array(decisions)


def compare(primary, repeat):
    design = protocol("cluster")
    first, model, a, choices = read_allocation(primary, design)
    second, other, b, repeat_choices = read_allocation(repeat, design)
    if (first["operation"] != "train" or second["operation"] != "confirm"
            or first["allocation"] == second["allocation"] or model != other
            or not np.array_equal(choices, repeat_choices)):
        raise ValueError("Expected independent allocations, identical policies and identical decisions")

    times = np.stack([a, b])
    ann = MODES.index("ann")
    log_ratio = np.log(times[:, :, :, [ann]] / times)
    estimates = 1 - np.exp(np.median(log_ratio, axis=2).mean(axis=(0, 1)))
    rng = np.random.default_rng(30711)
    sizes = np.array([case["config"]["cells"] for case in design["test"]])
    # Preserve the number of physical cases at each mesh size. Both allocations see
    # the same sampled cases. Within each case, resample complete paired rounds.
    sampled = []
    for size in np.unique(sizes):
        indices = np.flatnonzero(sizes == size)
        sampled.append(rng.choice(indices, size=(5000, len(indices)), replace=True))
    sampled_cases = np.concatenate(sampled, axis=1)
    draws = []
    for allocation in log_ratio:
        rounds = rng.integers(a.shape[1], size=(*sampled_cases.shape, a.shape[1]))
        values = allocation[sampled_cases[:, :, None], rounds]
        draws.append(np.median(values, axis=2).mean(axis=1))
    gains = 1 - np.exp(np.mean(draws, axis=0))
    controls = [MODES.index(arm) for arm in ("constant", "stump", "neighbor")]
    return {
        "allocations": [first["allocation"], second["allocation"]],
        "metric": "Median log ANN/control ratio over paired rounds, then equal weight across physical cases and both allocations. Convert to fraction of wall time saved.",
        "uncertainty": "Descriptive 95% interval from 5000 within-size case and paired-round resamples, conditional on these two allocations and frozen models.",
        "arms": {arm: {
            "fraction_saved": float(estimates[j]),
            "interval_95": np.quantile(gains[:, j], [.025, .975]).tolist(),
            "cases_with_same_pair": int(np.all(choices[:, ann] == choices[:, j], axis=1).sum()),
            "paired_wins_for_ann": int((times[:, :, :, ann] < times[:, :, :, j]).sum()),
            "paired_rounds": int(np.prod(times.shape[:3])),
        } for j, arm in enumerate(MODES) if arm != "ann"},
        "lower_5pct_gain_vs_strongest_conventional": float(np.quantile(gains[:, controls].min(axis=1), .05)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, compare(args.primary, args.repeat))

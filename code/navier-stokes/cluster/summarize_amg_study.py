"""Summarize full-simulation AMG comparisons without dropping missing or losing cases."""
import argparse
import json
from math import exp, isfinite, log
from pathlib import Path
from statistics import mean, median


MODES = ("fixed", "constant", "rule", "ann")


def read(path):
    return json.loads(path.read_text())


def check_run(run, steps, backend):
    elapsed = run["seconds"]
    if not isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid wall time")
    for role, count in (("velocity", 2 * steps), ("pressure", steps + 1)):
        solver = run["linear"][role]
        if solver["solves"] != count or solver["preconditioner"] not in ("hypre", "ruge-stuben"):
            raise ValueError("Missing AMG solves")
        if backend == "petsc-cuda" and (solver["matrix_type"], solver["vector_type"]) != ("seqaijcusparse", "seqcuda"):
            raise ValueError("CUDA operator type mismatch")
    errors = run["field_differences"]
    values = [errors[key] for key in ("u", "v", "p")] if isinstance(errors, dict) else errors
    if len(values) != 3 or any(not 0 <= v <= tol for v, tol in zip(values, (1e-6, 1e-6, 1e-5))):
        raise ValueError("Field check failed")
    return elapsed


def summarize(directory):
    design_path = directory / "design.json"
    design = read(design_path if design_path.exists() else directory / "split.json")
    backend = design["backend"]
    polynomial = "modes" in design and "device_ann" in design["modes"]
    if polynomial:
        modes, ann, rounds_expected = design["modes"], "device_ann", design["rounds"]
    else:
        modes, ann = MODES, "ann"
        if "paired_rounds" in design:
            rounds_expected = design["paired_rounds"]
        else:
            rounds_expected = 4 * design.get("blocks", 2 if backend == "petsc-cuda" else 1)
    controls = [mode for mode in modes if mode != ann]
    tests = next(design[key] for key in ("tests", "test", "eval") if key in design)
    cases = []
    for cfg in tests:
        cells, grading = cfg["cells"], cfg["wall_grading"]
        if polynomial:
            name = f"case-{cells}-{cfg['viscosity']:g}"
            waves = cfg["x_waves"], cfg["y_waves"]
            if waves != (1, 1):
                name += f"-waves{waves[0]}x{waves[1]}"
        else:
            name = f"case-{cells}-grading{grading:g}"
        path = directory / (name + ".json")
        rounds = []
        if path.exists():
            payload = read(path)
            if not polynomial and payload["config"] != cfg:
                raise ValueError(f"Settings differ from test design in {path.name}")
            rounds = payload if polynomial else payload["rounds"]
        if len(rounds) > rounds_expected:
            raise ValueError(f"Excess measured rounds in {path.name}")
        row = {"config": cfg, "rounds": len(rounds), "expected": rounds_expected}
        times = {mode: [] for mode in modes}
        for rep in rounds:
            if sorted(rep["order"]) != sorted(modes) or set(rep["runs"]) != set(modes):
                raise ValueError(f"Incomplete paired round in {path.name}")
            for mode in modes:
                times[mode].append(check_run(rep["runs"][mode], cfg["steps"], backend))
        if rounds:
            row["median_seconds"] = {m: median(t) for m, t in times.items()}
            row["ann_wins"] = {m: sum(a < b for a, b in zip(times[ann], times[m])) for m in controls}
            row["ann_paired_median_savings_percent"] = {
                m: median(100 * (1 - a / b) for a, b in zip(times[ann], times[m]))
                for m in controls}
            if not polynomial:
                # Compare the settings recorded by the solver. Different initial
                # guesses in polynomial studies can use exactly the same AMG settings.
                keys = ("preconditioner", "theta", "hierarchy_options")
                row["same_recorded_amg_settings"] = {
                    m: all(rep["runs"][ann]["linear"][role].get(key)
                           == rep["runs"][m]["linear"][role].get(key)
                           for rep in rounds for role in ("velocity", "pressure") for key in keys)
                    for m in controls}
        cases.append(row)
    result = {"backend": backend, "cases": cases,
              "complete": bool(cases) and all(c["rounds"] == rounds_expected for c in cases)}
    if result["complete"]:
        result["ann_wall_time_reduction_percent"] = {}
        result["ann_case_savings"] = {}
        medians = [case["median_seconds"] for case in cases]
        for mode in controls:
            ratios = [times[ann] / times[mode] for times in medians]
            percentages = [100 * (1 - ratio) for ratio in ratios]
            seconds = [times[mode] - times[ann] for times in medians]
            # Keep the preregistered geometric mean for the confirmation decision.
            result["ann_wall_time_reduction_percent"][mode] = 100 * (1 - exp(mean(map(log, ratios))))
            result["ann_case_savings"][mode] = {
                "mean_percent": mean(percentages), "median_percent": median(percentages),
                "mean_seconds": mean(seconds), "median_seconds": median(seconds),
                "median_of_case_paired_medians_percent": median(
                    case["ann_paired_median_savings_percent"][mode] for case in cases),
                "cases_faster": sum(ratio < 1 for ratio in ratios), "cases_total": len(cases)}
            if not polynomial:
                result["ann_case_savings"][mode]["cases_with_same_amg_settings"] = sum(
                    case["same_recorded_amg_settings"][mode] for case in cases)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.measurements), indent=2, allow_nan=False))

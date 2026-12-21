"""Untimed causal audit of CG histories in the frozen joint-threshold screen."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ns_amg import fem
from ns_amg.linear import AMGSolver
from screen_joint_threshold_wall import BASE, GRID, design, run, save


def audit(case):
    runs = []
    for ip in range(len(GRID)):
        reference_rhs = []
        for iv in (BASE[0], 0, 1, 2):
            solvers, relative_changes = [], []

            class RecordedCG(AMGSolver):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.is_pressure = bool(solvers)
                    solvers.append(self)

                def solve(self, rhs, initial_guess=None):
                    if self.is_pressure:
                        if iv == BASE[0]:
                            reference_rhs.append(rhs.copy())
                        else:
                            reference = reference_rhs[len(self.records)]
                            change = np.linalg.norm(rhs-reference) / max(np.linalg.norm(reference),1e-30)
                            relative_changes.append(float(change))
                    return super().solve(rhs, initial_guess=initial_guess)

            with patch.object(fem, "AMGSolver", RecordedCG):
                _, fields = run(case, iv, ip)
            if iv == BASE[0]:
                reference_fields = fields
            error = {f:float(np.max(np.abs(fields[f]-reference_fields[f]))) for f in ("u","v","p")}
            if not np.isfinite(list(error.values())).all() or max(error["u"],error["v"])>1e-6 or error["p"]>1e-5:
                raise RuntimeError(f"Audit field disagreement on {case}: {error}")
            runs.append({"iv":iv,"ip":ip, "relative_pressure_rhs_changes":relative_changes,
                         "iterations":{r:[s["iterations"] for s in solver.records]
                                       for r,solver in zip(("velocity","pressure"),solvers)},
                         "field_differences":error})
    changed, compared, vs_base_changed, vs_base_count = 0,0,0,0
    for ip in range(len(GRID)):
        pressure = np.array([r["iterations"]["pressure"] for r in runs if r["ip"]==ip])
        changed += int(np.count_nonzero(np.ptp(pressure, axis=0)))
        compared += pressure.shape[1]
        vs_base_changed += int(np.count_nonzero(pressure[1:] != pressure[0]))
        vs_base_count += pressure[1:].size
    return {"case":case,"pairs":runs,"changing_pressure_steps":changed,"pressure_steps":compared,
            "different_pressure_cg_counts_vs_baseline_velocity":vs_base_changed,
            "pressure_cg_comparisons_vs_baseline_velocity":vs_base_count}


def main(directory):
    protocol = json.loads((directory/"design.json").read_text())
    if protocol["training"] != design()["training"] or not (directory/"screen.json").exists():
        raise ValueError("Expected a completed, matching frozen training screen")
    reports = [audit(c) for c in protocol["training"]]
    save(directory/"iteration-audit.json", {"training_only":True,"timings_used":False,"cases":reports})
    print("Variable-pressure-CG positions",sum(r["changing_pressure_steps"] for r in reports),
          "of",sum(r["pressure_steps"] for r in reports))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    main(p.parse_args().directory)

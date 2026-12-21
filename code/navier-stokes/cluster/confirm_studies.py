"""Replicate the first qualifying GPU study, in manifest order, in this PBS allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from summarize_amg_study import summarize


SCRIPTS = {"graded": ("graded.pbs", "model.npz"), "hierarchy": ("hierarchy.pbs", "model.npz"),
           "poly-native": ("device-polynomial.pbs", "polynomial.npz")}


def qualifies(report):
    if not report["complete"] or report["backend"] != "petsc-cuda":
        return False
    gains = report["ann_wall_time_reduction_percent"]
    baseline = gains.get("fixed", gains.get("baseline"))
    return baseline is not None and baseline >= 10 and all(delta > 0 for delta in gains.values())


def main(manifest, output, evaluate_only):
    entries = json.loads(manifest.read_text())
    result = {"criterion": "At least 10% less wall time than warm 0.5 and less time than every "
                           "matched control, using the geometric mean of all predeclared case-median ratios",
              "candidates": [], "selected": None}
    choice = None
    for entry in entries:
        name = entry["kind"]
        script, weights = SCRIPTS[name]
        directory = Path(entry["measurements"])
        summary = {"kind": name, "measurements": str(directory)}
        try:
            report = summarize(directory)
            summary.update(report)
            eligible = qualifies(report)
            if eligible:
                model = directory / weights
                summary["weights_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
                if choice is None:
                    result["selected"] = name
                    choice = (script, Path(entry["repository"]), directory)
        except (OSError, ValueError, KeyError, StopIteration) as error:
            summary["error"] = str(error)
            eligible = False
        summary["qualifies"] = eligible
        result["candidates"].append(summary)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if choice is None or evaluate_only:
        return
    script, repository, directory = choice
    if not os.environ.get("PBS_JOBID"):
        raise RuntimeError("A fresh PBS GPU allocation is required for confirmation")
    env = dict(os.environ, PBS_O_WORKDIR=str(repository), NS_CONFIRM_FROM=str(directory))
    subprocess.run(["bash", str(repository / "code/navier-stokes/cluster" / script)],
                   cwd=repository, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    main(args.manifest, args.output, args.evaluate_only)

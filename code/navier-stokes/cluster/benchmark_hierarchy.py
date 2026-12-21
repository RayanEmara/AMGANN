"""Fit a selector for the cost of GPU BoomerAMG hierarchies on warm trajectories."""
import argparse
from dataclasses import asdict, fields
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from benchmark_graded import ROLES, collect, compare, features, fit_controls, settings
from benchmark_selector import VelocitySelector, train
from ns_amg.fem import Config
from ns_amg.linear import BoomerChoice, SolverChoice
from ns_amg.pipeline import new_directory, versions, write_json


# The scalar .5 is the unchanged project baseline. Each alternative is a full
# multigrid V-cycle, using CG on the identical physical operator.
ACTIONS = (0.5, 0.1, 0.3, 0.7,
           BoomerChoice(theta=0.3, interpolation="direct"),
           BoomerChoice(theta=0.7, interpolation="direct"),
           BoomerChoice(theta=0.3, max_entries=2),
           BoomerChoice(theta=0.7, max_entries=2),
           BoomerChoice(theta=0.3, aggressive_levels=1),
           BoomerChoice(theta=0.7, aggressive_levels=1))
TRAIN_SIZES = (48, 88, 152, 200)
TEST_SIZES = (132, 208)


def inputs(cfg, role):
    return [*features(cfg, role), np.log2(cfg.steps)]


def study_design():
    train_configs = []
    for i, size in enumerate(TRAIN_SIZES):
        for j, grading in enumerate((0., 1.0, 2.0)):
            for k, steps in enumerate((8, 40)):
                nu = (0.01, 0.25)[(i + j + k) % 2]
                train_configs.append(settings(size, grading, nu, steps))
    tests = [settings(size, grading, 0.05, 24) for size in TEST_SIZES for grading in (0., 1.0, 2.0)]
    design = {"train": [asdict(c) for c in train_configs], "test": [asdict(c) for c in tests],
              "actions": [asdict(a if isinstance(a, SolverChoice) else SolverChoice(theta=a)) for a in ACTIONS],
              "backend": "petsc-cuda", "structured": True, "paired_rounds": 8,
              "primary": "Equal-weight geometric mean of case median ANN/fixed wall ratios; report every case",
              "controls": "Train-only per-role constant and one-split rule on the identical action set"}
    return train_configs, tests, design


def checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    write_json(temp, payload)
    temp.replace(path)


def normalize_config(raw):
    # The live study predates the selectable wave counts. Its original flow
    # is exactly (1, 1); only these two optional fields may be absent.
    raw = dict(raw)
    supported = {field.name for field in fields(Config)}
    for key in ("x_waves", "y_waves"):
        if key in supported:
            raw.setdefault(key, 1)
        elif raw.get(key) == 1:
            del raw[key]
    return raw


def source_design(source, design):
    raw = (source / "design.json").read_bytes()
    saved = json.loads(raw)
    for split in ("train", "test"):
        saved[split] = [normalize_config(c) for c in saved[split]]
    if saved != design:
        raise ValueError("Source hierarchy design differs from this study")
    return hashlib.sha256(raw).hexdigest()


def read_labels(path):
    if not path.exists():
        return [], False
    raw = path.read_text().strip()
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        # Old jobs wrote the array in-place. A walltime kill can leave its
        # final object incomplete; keep only finished, decodable objects.
        if raw and not raw.startswith("["):
            raise
        decoder, rows, cursor = json.JSONDecoder(), [], 1
        while cursor < len(raw):
            cursor += len(raw[cursor:]) - len(raw[cursor:].lstrip())
            if cursor == len(raw):
                break
            try:
                value, cursor = decoder.raw_decode(raw, cursor)
            except json.JSONDecodeError:
                break
            rows.append(value)
            cursor += len(raw[cursor:]) - len(raw[cursor:].lstrip())
            if cursor == len(raw):
                break
            if raw[cursor] != ",":
                raise ValueError("Malformed hierarchy label checkpoint")
            cursor += 1
        return rows, True
    if not isinstance(rows, list):
        raise ValueError("Expected an array of hierarchy labels")
    return rows, False


def validated_labels(source, configs):
    raw, truncated = read_labels(source / "labels.json")
    expected = {cfg for cfg in configs}
    rows = {}
    for row in raw:
        full = normalize_config(row["config"])
        cfg, role = Config(**full), row["role"]
        if (full != asdict(cfg) or cfg not in expected or role not in ROLES or row["split"] != "train"
                or np.shape(row["features"]) != (5,)
                or not np.allclose(row["features"], inputs(cfg, role), rtol=1e-10, atol=1e-12)):
            raise ValueError("Checkpoint label does not match a training case")
        key = cfg, role
        if key in rows:
            raise ValueError("Repeated checkpoint label")
        n = len(ACTIONS)
        samples, costs = row["seconds"], row["cost_ratio"]
        failures = {int(i) for i in row["failures"]}
        if (len(samples) != n or len(costs) != n or 0 in failures
                or not failures.issubset(range(n))):
            raise ValueError("Invalid checkpoint actions")
        for i, times in enumerate(samples):
            t = np.asarray(times, dtype=float)
            if (t.ndim != 1 or len(t) > 3 or (i not in failures and len(t) != 3)
                    or not np.isfinite(t).all() or (t <= 0).any()):
                raise ValueError("Invalid or incomplete action timings")
        ratios = [100. if i in failures else np.median(t) / np.median(samples[0])
                  for i, t in enumerate(samples)]
        if not np.allclose(costs, ratios, rtol=1e-10, atol=1e-12):
            raise ValueError("Checkpoint costs disagree with measured replay times")
        rows[key] = {**row, "config": full}
    return rows, truncated


def validate_model(path):
    model = VelocitySelector(path)
    scores = model.scores(np.zeros(5, dtype=np.float32))
    if scores.shape != (len(ACTIONS),) or not np.isfinite(scores).all():
        raise ValueError("Invalid frozen hierarchy cost model")


def validate_controls(controls):
    for role in ROLES:
        item = controls[role]
        col, cut, low, high = item["rule"]
        indices = (item["constant"], low, high)
        if (not isinstance(col, int) or col not in range(5) or not np.isfinite(cut)
                or any(not isinstance(i, int) or i not in range(len(ACTIONS)) for i in indices)):
            raise ValueError("Invalid frozen hierarchy control")


def evaluate(output, *, confirm=None, resume=None, source_name=None):
    if confirm and resume:
        raise ValueError("Choose either confirmation or resumption")
    train_configs, tests, design = study_design()
    keys = [(c, role) for c in train_configs for role in ROLES]
    source = confirm or resume
    if source and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("The new result directory must be outside the source checkpoint")
    design_hash = source_design(source, design) if source else None
    out = new_directory(output)
    checkpoint(out / "design.json", design)
    saved, truncated = validated_labels(source, train_configs) if source else ({}, False)
    recovered = len(saved)
    source_provenance = {}
    if source and (source / "provenance.json").is_file():
        source_provenance = json.loads((source / "provenance.json").read_text())
    evaluation_seed = 291 if confirm else source_provenance.get("evaluation_seed", 280)
    if evaluation_seed not in (280, 291):
        raise ValueError("Unrecognized hierarchy evaluation seed")
    reused_model = bool(source and (source / "model.npz").is_file())
    recovery_notes = []
    if reused_model:
        try:
            validate_model(source / "model.npz")
        except (BadZipFile, EOFError, ValueError) as exc:
            if not resume:
                raise
            # np.savez in the original job did not atomically publish weights.
            recovery_notes.append(f"Could not read frozen model; refitting from training roles: {exc}")
            reused_model = False
        expected_hash = source_provenance.get("model_sha256")
        if reused_model and expected_hash and hashlib.sha256((source / "model.npz").read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Source frozen model differs from its recorded digest")
    if confirm and not reused_model:
        raise ValueError("Confirmation requires frozen model.npz")
    controls = None
    if reused_model and (source / "controls.json").is_file():
        try:
            controls = json.loads((source / "controls.json").read_text())
        except json.JSONDecodeError:
            if not resume:
                raise
            recovery_notes.append("Incomplete controls file; rebuilding controls from training roles.")
    if confirm and controls is None:
        raise ValueError("Confirmation requires frozen controls.json")
    provenance = {"operation": "confirm" if confirm else "resume" if resume else "train",
                  "source": source_name or (str(source.resolve()) if source else None),
                  "source_design_sha256": design_hash, "recovered_roles": recovered,
                  "recovered_truncated_array": truncated, "reused_model": reused_model,
                  "fresh_evaluation": True, "evaluation_seed": evaluation_seed,
                  "recovery_notes": recovery_notes}
    checkpoint(out / "provenance.json", provenance)

    def ordered():
        return [saved[k] for k in keys if k in saved]

    if saved:
        provenance["source_training_roles"] = [{"train_index": i, "role": role}
                                               for i, cfg in enumerate(train_configs) for role in ROLES
                                               if (cfg, role) in saved]
        provenance["recovered_labels_sha256"] = hashlib.sha256(
            json.dumps(ordered(), sort_keys=True).encode()).hexdigest()
        checkpoint(out / "provenance.json", provenance)
        checkpoint(out / "labels.json", ordered())
    rng = np.random.default_rng(280)
    start = perf_counter()
    if not confirm:
        for cfg in train_configs:
            missing = [r for r in ROLES if (cfg, r) not in saved]
            if reused_model and controls is not None:
                missing = []
            for row in collect(cfg, "petsc-cuda", 3, rng, True, actions=ACTIONS,
                               feature_fn=inputs, needed_roles=missing):
                saved[cfg, row["role"]] = row
                checkpoint(out / "labels.json", ordered())
                print("labelled", cfg.cells, cfg.wall_grading, cfg.steps, row["role"], flush=True)
    rows = ordered()
    if controls is None:
        if len(rows) != len(keys):
            raise ValueError("Incomplete label set for control fitting")
        controls = fit_controls(rows)
    validate_controls(controls)
    checkpoint(out / "controls.json", controls)
    path = out / "model.npz"
    if reused_model:
        shutil.copyfile(source / "model.npz", path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    else:
        temp = train(rows, out, "staging-model.npz")
        validate_model(temp)
        temp.replace(path)
    provenance.update(collected_roles=len(saved) - recovered,
                      model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    checkpoint(out / "provenance.json", provenance)
    if reused_model and (source / "training.json").is_file():
        shutil.copyfile(source / "training.json", out / "source-training.json")
    elapsed = perf_counter() - start
    checkpoint(out / "training.json", {"offline_seconds": elapsed if not recovered and not reused_model else None,
               "seconds_this_allocation": elapsed, "versions": versions("petsc-cuda")})
    if evaluation_seed == 291:
        # Confirmation uses a separate RNG, without consuming replay orders.
        rng = np.random.default_rng(291)
    for cfg in tests:
        compare(cfg, path, controls, "petsc-cuda", rng, out, 2, True, actions=ACTIONS, feature_fn=inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--confirm", type=Path, help="Independently replicate a frozen model and controls")
    source.add_argument("--resume", type=Path, help="Reuse training-role labels or a frozen model; retime all test cases")
    parser.add_argument("--source-name", help="Original host checkpoint path when mounted into the container")
    args = parser.parse_args()
    evaluate(args.output, confirm=args.confirm, resume=args.resume, source_name=args.source_name)

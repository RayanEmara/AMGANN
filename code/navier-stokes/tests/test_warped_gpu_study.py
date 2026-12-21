import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pytest


CLUSTER = Path(__file__).resolve().parents[1] / "cluster"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(CLUSTER))
    import benchmark_warped_gpu
    return benchmark_warped_gpu


def test_frozen_gpu_design_and_device_audit(study):
    d = study.protocol("cluster")
    assert len(d["train"]) == 24 and len(d["test"]) == 8
    assert {c["config"]["cells"] for c in d["test"]} == {52, 76}
    assert {c["strength"] for c in d["train"]}.isdisjoint(c["strength"] for c in d["test"])
    assert {c["config"]["cells"] for c in d["train"]}.isdisjoint(c["config"]["cells"] for c in d["test"])
    assert all(c["config"]["steps"] == 24 and c["config"]["warm_start"] for c in d["train"] + d["test"])
    valid = {"matrix_type": "seqaijcusparse", "vector_type": "seqcuda", "preconditioner": "hypre", "theta": .5}
    study.audit_device({"velocity": valid, "pressure": valid}, "petsc-cuda")
    with pytest.raises(ValueError, match="CUDA"):
        study.audit_device({"velocity": valid, "pressure": {**valid, "vector_type": "seq"}}, "petsc-cuda")


def file_hashes(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}


def test_resume_keeps_complete_cases_and_restarts_partial_case_in_one_allocation(study, tmp_path, monkeypatch):
    labels, partial, resumed, confirm = [tmp_path / s for s in ("labels", "partial", "resumed", "confirm")]

    def limit(fn, maximum):
        count = 0
        def wrapped(*args, **kwargs):
            nonlocal count
            if count >= maximum:
                raise InterruptedError("simulated walltime")
            count += 1
            return fn(*args, **kwargs)
        return wrapped

    monkeypatch.setenv("NS_ALLOCATION", "first")
    with monkeypatch.context() as m:
        m.setattr(study, "collect", limit(study.collect, 2))
        with pytest.raises(InterruptedError):
            study.run(labels, profile="cpu-smoke")
    assert len(list(labels.glob("label-*.json"))) == 2
    old_labels = file_hashes(labels)
    monkeypatch.setenv("NS_ALLOCATION", "second")
    with monkeypatch.context() as m:
        m.setattr(study, "paired_round", limit(study.paired_round, 3))
        with pytest.raises(InterruptedError):
            study.run(partial, profile="cpu-smoke", resume=labels)
    assert file_hashes(labels) == old_labels
    assert study.read_json(partial / "training.json")["recovered_cases"] == 2
    partial_hashes = file_hashes(partial)
    saved_rows = study.read_json(partial / "test-000.json")["payload"]["rounds"]
    assert len(saved_rows) == 3
    with monkeypatch.context() as m:
        m.setattr(study, "collect", limit(study.collect, 0))
        m.setattr(study, "paired_round", limit(study.paired_round, 10))
        monkeypatch.setenv("NS_ALLOCATION", "third")
        study.run(resumed, profile="cpu-smoke", resume=partial)
    assert file_hashes(partial) == partial_hashes
    rows = study.read_json(resumed / "test-000.json")["payload"]["rounds"]
    assert rows[:3] != saved_rows and len(rows) == 10
    assert [r["allocation"] for r in rows] == ["third"]*10
    reuse = tmp_path / "reuse"
    with monkeypatch.context() as m:
        m.setattr(study, "collect", limit(study.collect, 0))
        m.setattr(study, "paired_round", limit(study.paired_round, 0))
        study.run(reuse, profile="cpu-smoke", resume=resumed)
    assert study.read_json(reuse / "test-000.json") == study.read_json(resumed / "test-000.json")
    monkeypatch.setenv("NS_ALLOCATION", "fourth")
    with monkeypatch.context() as m:
        m.setattr(study, "collect", limit(study.collect, 0))
        study.run(confirm, profile="cpu-smoke", confirm=resumed)
    fresh = study.read_json(confirm / "test-000.json")["payload"]
    assert fresh["rounds"] != rows and all(r["allocation"] == "fourth" for r in fresh["rounds"])
    assert study.read_json(confirm / "frozen.json") == study.read_json(resumed / "frozen.json")
    for origin, allocation, image in ((confirm, "fifth", ""), (resumed, "sixth", "changed-image")):
        with monkeypatch.context() as m:
            m.setenv("NS_ALLOCATION", allocation)
            if image:
                m.setenv("NS_IMAGE_SHA256", image)
            m.setattr(study, "collect", limit(study.collect, 0))
            destination = tmp_path / allocation
            study.run(destination, profile="cpu-smoke", resume=origin)
        fresh = study.read_json(destination / "test-000.json")["payload"]
        assert [r["allocation"] for r in fresh["rounds"]] == [allocation]*10
    packet = study.read_json(resumed / "test-000.json")
    packet["payload"]["rounds"][0]["runs"]["ann"]["seconds"] = 0.000001
    broken = tmp_path / "tampered.json"
    broken.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="checksum"):
        study.read_checkpoint(broken, {})


def test_pbs_deadline_covers_launcher_and_has_optional_default(tmp_path):
    dummy = tmp_path / "code/navier-stokes/cluster/run_warped_gpu.sh"
    dummy.parent.mkdir(parents=True)
    marker = tmp_path / "started"
    dummy.write_text('echo started > "$MARKER"\nexec sleep "${DELAY:-0}"\n')
    env = {**os.environ, "PBS_O_WORKDIR": str(tmp_path), "MARKER": str(marker)}
    env.pop("NS_STOP_EPOCH", None)
    command = ["bash", str(CLUSTER / "warped.pbs")]
    assert subprocess.run(command, env={**env, "NS_STOP_EPOCH": str(int(time.time())-1)}).returncode == 124
    assert not marker.exists()
    subprocess.run(command, env=env, check=True)
    assert marker.exists()
    # Allow a short execution period followed by a timeout while the launcher
    # would otherwise keep running. The numeric epoch includes the 20s margin.
    result = subprocess.run(command, env={**env, "NS_STOP_EPOCH": str(int(time.time())+22), "DELAY":"30"},
                            timeout=8)
    assert result.returncode == 124

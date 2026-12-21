"""Resume real label ordering and paired-round orchestration with a CPU test backend."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
import benchmark_graded as graded
import benchmark_hierarchy as hierarchy


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def study(monkeypatch):
    monkeypatch.setattr(hierarchy, "TRAIN_SIZES", (8,))
    monkeypatch.setattr(hierarchy, "TEST_SIZES", (10,))
    monkeypatch.setattr(hierarchy, "versions", lambda backend: {"test": True})
    calls = []
    def simulate(cfg, *args, **kwargs):
        matrices = {role: (cfg, role) for role in graded.ROLES}
        return None, None, (matrices, dict.fromkeys(graded.ROLES))
    def replay(matrix, sequence, choice, rtol, **kwargs):
        calls.append((matrix, choice))
        return 1 + choice.theta
    def timed(*args):
        return {"seconds": 1.25}, {k: np.zeros(2) for k in ("u", "v", "p")}
    monkeypatch.setattr(graded, "simulate", simulate)
    monkeypatch.setattr(graded, "replay", replay)
    monkeypatch.setattr(graded, "timed", timed)
    return calls


@pytest.mark.parametrize("frozen", [False, True])
def test_resume_replays_missing_roles_and_retimes_all_cases(tmp_path, monkeypatch, study, frozen):
    original, source, output = [tmp_path / n for n in ("original", "source", "resumed")]
    hierarchy.evaluate(original)
    full_calls = study.copy()
    study.clear()
    source.mkdir()
    old = read(original / "design.json")
    for cfg in old["train"] + old["test"]:
        del cfg["x_waves"], cfg["y_waves"]
    (source / "design.json").write_text(json.dumps(old))
    # Include an arbitrary complete role after a gap and a legacy torn tail.
    rows = read(original / "labels.json")
    selected = [0, 1, 2, 5]
    saved = [dict(rows[i], config={k: v for k, v in rows[i]["config"].items()
                                  if k not in ("x_waves", "y_waves")}) for i in selected]
    (source / "labels.json").write_text(json.dumps(saved)[:-1] + ', {"config":')
    case_path = next(original.glob("case-*.json"))
    (source / case_path.name).write_text('{"stale_timings": true}')
    if frozen:
        for name in ("model.npz", "controls.json"):
            (source / name).write_bytes((original / name).read_bytes())
        monkeypatch.setattr(hierarchy, "train", lambda *args: pytest.fail("Re-fit frozen model"))
    original_bytes = {p.name: p.read_bytes() for p in source.iterdir()}
    hierarchy.evaluate(output, resume=source)
    assert original_bytes == {p.name: p.read_bytes() for p in source.iterdir()}
    for path in original.glob("case-*.json"):
        assert read(path) == read(output / path.name)
    assert read(original / "controls.json") == read(output / "controls.json")
    provenance = read(output / "provenance.json")
    assert provenance["recovered_roles"] == len(selected)
    assert provenance["reused_model"] == frozen and provenance["recovered_truncated_array"]
    if frozen:
        assert not study
        assert (original / "model.npz").read_bytes() == (output / "model.npz").read_bytes()
    else:
        keys = [(hierarchy.Config(**rows[i]["config"]), rows[i]["role"]) for i in selected]
        assert study == [call for call in full_calls if call[0] not in keys]
        assert read(original / "labels.json") == read(output / "labels.json")
        with np.load(original / "model.npz") as a, np.load(output / "model.npz") as b:
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])


def test_resume_rejects_different_design(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    _, _, design = hierarchy.study_design()
    design["actions"].reverse()
    (source / "design.json").write_text(json.dumps(design))
    with pytest.raises(ValueError, match="design"):
        hierarchy.evaluate(tmp_path / "new", resume=source)


def test_resume_confirmation_preserves_independent_order(tmp_path, monkeypatch, study):
    original, confirmation, resumed = [tmp_path / n for n in ("a", "b", "c")]
    hierarchy.evaluate(original)
    monkeypatch.setattr(hierarchy, "train", lambda *args: pytest.fail("Re-fit frozen model"))
    study.clear()
    hierarchy.evaluate(confirmation, confirm=original)
    hierarchy.evaluate(resumed, resume=confirmation)
    assert not study
    assert read(resumed / "provenance.json")["evaluation_seed"] == 291
    for path in confirmation.glob("case-*.json"):
        assert read(path) == read(resumed / path.name)
    assert any(read(p) != read(original / p.name) for p in confirmation.glob("case-*.json"))


def test_recover_truncated_model_or_controls_from_finished_labels(tmp_path, study):
    source, repair, next_run = [tmp_path / n for n in ("a", "b", "c")]
    hierarchy.evaluate(source)
    study.clear()
    model = source / "model.npz"
    model.write_bytes(model.read_bytes()[:100])
    hierarchy.evaluate(repair, resume=source)
    assert not study
    assert not read(repair / "provenance.json")["reused_model"]
    (repair / "controls.json").write_text('{"velocity":')
    hierarchy.evaluate(next_run, resume=repair)
    assert not study
    assert read(next_run / "provenance.json")["reused_model"]
    assert read(next_run / "controls.json") == read(source / "controls.json")

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cluster"))
    import scaled_warped
    import fit_scaled_warped
    return scaled_warped, fit_scaled_warped


@pytest.mark.parametrize("backend", ["pyamg", "petsc-cuda"])
def test_nested_cases_and_disjoint_meshes(study, backend):
    data, _ = study
    small = list(data.design(backend, "5k"))
    large = list(data.design(backend, "50k"))
    assert len(small) == 700 and len(large) == 5200
    assert small[:500] == large[:500]
    assert small[500:] == large[5000:]
    assert len({(s["case"]["config"]["cells"], s["case"]["strength"]) for s in large}) == 5200
    for specs in (small, large):
        meshes = [{s["case"]["config"]["cells"] for s in specs if s["split"] == split}
                  for split in ("train", "validation", "test")]
        assert len(set.union(*meshes)) == sum(map(len, meshes)) == 14


def test_resume_pack_and_fit(study, tmp_path, monkeypatch):
    data, training = study
    original = data.design

    def tiny(backend, size):
        return [s for s in original(backend, size) if s["index"] < 2]

    monkeypatch.setattr(data, "design", tiny)
    monkeypatch.setattr(training, "design", tiny)
    data.generate(tmp_path, "pyamg", "5k")
    monkeypatch.setattr(data, "collect", lambda *a, **k: pytest.fail("Recomputed a verified label"))
    data.generate(tmp_path, "pyamg", "50k", reverse=True)
    source = tmp_path / "data.npz"
    data.pack(tmp_path, "pyamg", "5k", source)
    with pytest.raises(ValueError, match="backend"):
        training.load_data(source, "petsc-cuda", "5k")
    with np.load(source) as packed:
        arrays = dict(packed)
    specs = json.loads(str(arrays["design"]))
    case = specs[0]["case"]
    for row, key in ((case, "strength"), (case["config"], "dt"), (case["config"], "viscosity")):
        row[key] = np.nextafter(row[key], np.inf)
    portable = tmp_path / "portable.npz"
    np.savez(portable, **{**arrays, "design": json.dumps(specs)})
    training.load_data(portable, "pyamg", "5k")
    case["strength"] += 1e-6
    np.savez(portable, **{**arrays, "design": json.dumps(specs)})
    with pytest.raises(ValueError, match="Unexpected case"):
        training.load_data(portable, "pyamg", "5k")
    for size, count in (("5k", 5004), ("50k", 50003)):
        result = training.fit(source, tmp_path / size, "pyamg", size)
        assert result["cases"] == dict(train=2, validation=2, test=2)
        assert result["model"]["parameters"] == count
        assert result["baseline"]["parameters"] == 142
        losses = [r["validation"] for r in result["model"]["loss"]]
        assert result["model"]["best_epoch"] == np.argmin(losses) + 1
        with np.load(tmp_path / size / "model.npz") as model, np.load(source) as dataset:
            assert sum(model[k].size for k in ("w1", "w2", "b1", "b2")) == count
            np.testing.assert_array_equal(model["mean"], dataset["features"][:2].mean(axis=(0, 1)))
    path = tmp_path / "train/label-00000.json"
    path.write_text(path.read_text().replace('"index": 0', '"index": 4'))
    with pytest.raises(ValueError, match="checksum"):
        data.pack(tmp_path, "pyamg", "5k", tmp_path / "bad.npz")


def test_failed_threshold_prevents_reporting_gain(study):
    _, training = study
    times = np.ones((1, 2, 6))
    times[0, 0, 1] = np.nan
    assert training.score(np.array([[1, 0]]), times, np.array([3.]))["projected_gain_vs_fixed"] is None

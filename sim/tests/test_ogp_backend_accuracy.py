import hashlib
import json
from pathlib import Path

import pytest

from sim.dynamics.orbit import reference_accuracy as accuracy


@pytest.mark.parametrize(("case", "epochs"), [("vanguard1", 13), ("cbers2", 25)])
def test_archived_cases_score_backends_separately(case, epochs, tmp_path):
    path = Path(accuracy.__file__).with_name("data") / f"{case}_teme_reference.json"
    result = accuracy.compare_backends(path, tmp_path, position_limit_m=1, velocity_limit_mm_s=1)
    assert result["fixture_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    for backend, row in result["backends"].items():
        assert row["epochs"] == epochs
        assert row["passed"] == (row["compared_epochs"] == epochs and
                                 row["max_position_error_m"] <= 1 and row["max_velocity_error_mm_s"] <= 1)
        csv = tmp_path / backend / "ogp_reference_errors.csv"
        detail = json.loads((csv.parent / "ogp_reference_validation_report.json").read_bytes())
        assert Path(row["errors_csv"]) == Path(detail["errors_csv"]) == csv.resolve()
        assert csv.is_file()
        assert row["passed"]
    assert json.loads((tmp_path / "backend_accuracy.json").read_text()) == result


def test_failed_backend_cannot_pass_partial_reference(monkeypatch, tmp_path):
    from dataclasses import replace

    original = accuracy.ogp_propagate_teme
    def fail_one(elements, t, *, backend="rust"):
        state = original(elements, t, backend=backend)
        return replace(state, error="test error") if backend == "python" and t == 0 else state
    monkeypatch.setattr(accuracy, "ogp_propagate_teme", fail_one)
    path = Path(accuracy.__file__).with_name("data") / "cbers2_teme_reference.json"
    result = accuracy.compare_backends(path, tmp_path, position_limit_m=1e9, velocity_limit_mm_s=1e9)
    failed = result["backends"]["python"]
    assert failed["compared_epochs"] == 24 and not failed["passed"]
    assert result["backends"]["rust"]["passed"]


@pytest.mark.parametrize("rerun", [False, True])
def test_backend_comparison_rejects_replaced_reference(monkeypatch, tmp_path, rerun):
    data = Path(accuracy.__file__).with_name("data")
    path = tmp_path / "case.json"
    path.write_bytes((data / "vanguard1_teme_reference.json").read_bytes())
    out = tmp_path / "results"
    if rerun:
        accuracy.compare_backends(path, out, position_limit_m=1, velocity_limit_mm_s=1)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    original = accuracy.ogp_propagate_teme

    def replace_fixture(elements, t, *, backend="rust"):
        if backend == "python" and t == 0:
            path.write_bytes((data / "cbers2_teme_reference.json").read_bytes())
        return original(elements, t, backend=backend)

    monkeypatch.setattr(accuracy, "ogp_propagate_teme", replace_fixture)
    with pytest.raises(ValueError, match="fixture changed"):
        accuracy.compare_backends(path, out, position_limit_m=1, velocity_limit_mm_s=1)
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_failed_verdict_publication_restores_both_backend_reports(monkeypatch, tmp_path):
    data = Path(accuracy.__file__).with_name("data")
    limits = dict(position_limit_m=1, velocity_limit_mm_s=1)
    accuracy.compare_backends(data / "vanguard1_teme_reference.json", tmp_path, **limits)
    (tmp_path / "rust" / "notes.txt").write_text("keep")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    original = Path.replace

    def fail_once(path, target):
        if target == tmp_path.resolve() / "backend_accuracy.json":
            monkeypatch.setattr(Path, "replace", original)
            raise OSError("failed to publish verdict")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", fail_once)
    with pytest.raises(OSError, match="failed to publish verdict"):
        accuracy.compare_backends(data / "cbers2_teme_reference.json", tmp_path, **limits)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_backend_directories_cannot_alias_one_another(tmp_path):
    path = Path(accuracy.__file__).with_name("data") / "vanguard1_teme_reference.json"
    (tmp_path / "python").mkdir()
    try:
        (tmp_path / "rust").symlink_to(tmp_path / "python", target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ValueError, match="symlink"):
        accuracy.compare_backends(path, tmp_path, position_limit_m=1, velocity_limit_mm_s=1)
    assert not (tmp_path / "backend_accuracy.json").exists()


def test_repeated_reference_row_cannot_count_as_a_new_epoch(tmp_path):
    data = Path(accuracy.__file__).with_name("data")
    case = json.loads((data / "vanguard1_teme_reference.json").read_bytes())
    case["samples"][-1] = dict(case["samples"][0], tsince_min=-0.0)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="Duplicate OGP reference epoch"):
        accuracy.run_ogp_reference_vector_validation(reference_path=path, output_dir=tmp_path)

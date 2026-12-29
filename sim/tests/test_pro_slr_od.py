from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from sim.pro_slr_od import (
    ProSlrOdError,
    ProSlrOdProblem,
    replay_evidence,
    run_pro_slr_od,
    validate_problem,
)
from sim.pro_slr_od.__main__ import main
from sim.pro_slr_od.core import _measurement_rows, _partition
from sim.slr_tracking import parse_ilrs_crd_v2_normal_points
from sim.utils.io import SafeReadError

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples/tracking_od/synthetic_problem.json"
CRD = REPO_ROOT / "examples/tracking_od/synthetic_crd_v2.np2"


def test_pro_slr_od_validates_runs_and_replays(tmp_path: Path) -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    assert problem.sigma_floor_ps == pytest.approx(50.0)
    assert problem.to_dict()["measurement"] == {"sigma_floor_ps": 50.0}
    validation = validate_problem(problem)
    assert validation["fit_count"] == 8
    assert validation["validation_count"] == 3
    assert validation["holdout_count"] == 3
    # The frozen example's 40-evaluation cap is an input contract. Test
    # convergence with an explicit independent budget: SciPy/BLAS builds can
    # need different iteration counts on this weakly observable short arc.
    assert problem.batch_max_nfev == 40
    problem = replace(problem, batch_max_nfev=80)
    output = tmp_path / "evidence"
    result = run_pro_slr_od(problem, output)
    assert result["status"] == "complete"
    assert result["batch_summary"]["solver"]["nfev"] <= 80
    assert result["batch_summary"]["solver"]["success"] is True
    assert result["sequential_summary"]["covariance_checks"]["all_symmetric_psd"] is True
    assert result["validation_statistics"]["finite"] is True
    assert result["holdout_statistics"]["finite"] is True
    assert result["claim_posture"]["calibrated_covariance"] is False
    assert replay_evidence(output)["status"] == "verified"


def test_frozen_example_evaluation_budget_is_honored(tmp_path: Path) -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    result = run_pro_slr_od(problem, tmp_path / "bounded-evidence")
    solver = result["batch_summary"]["solver"]
    assert problem.batch_max_nfev == 40
    assert solver["nfev"] <= problem.batch_max_nfev
    if not solver["success"]:
        assert result["batch_summary"]["quality_gates"]["evidence_status"] == "review_required"


def test_contract_evidence_and_external_file_reads_fail_closed(tmp_path: Path) -> None:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["typo"] = True
    with pytest.raises(ProSlrOdError, match="Unknown problem"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)

    output = tmp_path / "evidence"
    run_pro_slr_od(ProSlrOdProblem.from_json(EXAMPLE), output)
    summary = output / "pro_slr_od_summary.json"
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["status"] = "tampered"
    summary.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProSlrOdError, match="receipt mismatch"):
        replay_evidence(output)

    link = tmp_path / "linked-crd.np2"
    link.symlink_to(CRD)
    with pytest.raises(SafeReadError):
        parse_ilrs_crd_v2_normal_points(link)
    link.unlink()


def test_relative_output_path_replays_without_atomic_directory_drift(monkeypatch, tmp_path: Path) -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    monkeypatch.chdir(tmp_path)
    run_pro_slr_od(problem, Path("relative-evidence"))
    assert replay_evidence(Path("relative-evidence"))["status"] == "verified"


def test_replay_rejects_self_receipted_prediction_and_manifest_claims(tmp_path: Path) -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    forged = tmp_path / "forged-artifact"
    run_pro_slr_od(problem, forged)
    prediction = forged / "validation_predictions.csv"
    prediction.write_bytes(prediction.read_bytes() + b"FORGED\n")
    manifest_path = forged / "pro_slr_od_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = next(item for item in manifest["files"] if item["path"] == prediction.name)
    content = prediction.read_bytes()
    receipt.update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ProSlrOdError, match="every retained artifact"):
        replay_evidence(forged)

    contradicted = tmp_path / "contradicted-manifest"
    run_pro_slr_od(problem, contradicted)
    manifest_path = contradicted / "pro_slr_od_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "failed"
    manifest["problem_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ProSlrOdError, match="manifest claims"):
        replay_evidence(contradicted)


def test_partition_requires_distinct_validation_and_untouched_holdout() -> None:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["windows"]["fit_duration_s"] = 1200.0
    raw["windows"]["validation_duration_s"] = 50.0
    raw["windows"]["holdout_duration_s"] = 50.0
    with pytest.raises(ProSlrOdError, match="validation row"):
        validate_problem(ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent))


def test_slr_boundary_tolerance_does_not_pull_post_boundary_into_fit() -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    rows = _measurement_rows(problem)
    rows[8]["time_s"] = problem.fit_duration_s + 0.0005
    fit, validation, holdout = _partition(rows, problem)
    assert len(fit) == 8
    assert len(validation) == 3
    assert len(holdout) == 3
    assert rows[8] in validation


def test_measurement_sigma_floor_is_explicit_and_positive() -> None:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["measurement"] = {"sigma_floor_ps": 6671.281904}
    problem = ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)
    assert problem.sigma_floor_ps == pytest.approx(6671.281904)
    raw["measurement"]["sigma_floor_ps"] = 0.0
    with pytest.raises(ProSlrOdError, match="must be positive"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)


def test_process_noise_contract_errors_are_wrapped() -> None:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["sequential"]["spectral_density"] = "not-a-vector"
    with pytest.raises(ProSlrOdError, match="process noise is invalid"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)


def test_pro_slr_od_rejects_ambiguous_station_and_solver_inputs() -> None:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    first_code, first_station = next(iter(raw["station_catalog"].items()))
    raw["station_catalog"][first_code.lower()] = dict(first_station)
    with pytest.raises(ProSlrOdError, match="duplicate station code"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)

    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["batch"]["max_nfev"] = 120.5
    with pytest.raises(ProSlrOdError, match="positive integer"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)

    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["crd_text"] = None
    raw.pop("crd_path", None)
    with pytest.raises(ProSlrOdError, match="UTF-8 string"):
        ProSlrOdProblem.from_mapping(raw, base_dir=EXAMPLE.parent)


def test_cli_validate(tmp_path: Path, capsys) -> None:
    assert main(["validate", str(EXAMPLE)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"


def _midnight_problem(year: int, *, inferred: bool) -> ProSlrOdProblem:
    # Put the first point 100 s before midnight. The remaining 13 begin
    # at midnight, so an ordinary rollover preserves the example windows.
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    del raw["crd_path"]
    raw["object_id"] = "LAGEOS-1"
    for key in ("line1", "line2"):
        raw["template_tle"][key] = raw["template_tle"][key].replace("25544", "08820")
    lines = CRD.read_text(encoding="utf-8").splitlines()
    lines[2] = "H3 LAGEOS-1 7603901 0000 08820 0 1 0"
    lines[3] = lines[3].replace("2024", str(year))
    for i in range(14):
        fields = lines[4 + i].split()
        fields[1] = str((i * 100 - 100) % 86400)
        lines[4 + i] = " ".join(fields)
    if not inferred:
        previous = f"{year - 1} 12 31 23 58 20"
        first = f"H4 1 {previous} {previous} 0 1 1 1 1 1 2 0"
        lines[3:5] = [first, lines[4], "H8", lines[3]]
    raw["crd_text"] = "\n".join(lines) + "\n"
    return ProSlrOdProblem.from_mapping(raw)


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_crd_reparse_preserves_source_bytes_with_windows_newlines(monkeypatch, ending):
    from sim.pro_slr_od.pooled_forecast import _observations
    from sim.pro_slr_od.precision_fit import _bind_noise_epochs

    raw = _midnight_problem(2018, inferred=False).to_dict()
    raw["crd_text"] = raw["crd_text"].replace("\n", ending)
    raw["crd_sha256"] = hashlib.sha256(raw["crd_text"].encode("utf-8")).hexdigest()
    problem = ProSlrOdProblem.from_mapping(raw)
    original_open = Path.open

    def windows_open(path, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        if path.suffix == ".crd" and mode == "w" and newline is None:
            newline = "\r\n"
        return original_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", windows_open)
    assert {row["source_sha256"] for row in _measurement_rows(problem)} == {problem.crd_sha256}
    rows, omitted = _observations(problem)
    assert not omitted
    bound = _bind_noise_epochs(problem, rows)
    assert {row["slr_noise_session_reference"]["source_sha256"] for row in bound} == {problem.crd_sha256}


@pytest.mark.parametrize("inferred", [False, True])
def test_slr_validation_and_run_reject_leap_crossing(tmp_path: Path, inferred: bool) -> None:
    problem = _midnight_problem(2017, inferred=inferred)
    with pytest.raises(ProSlrOdError, match="UTC leap seconds"):
        validate_problem(problem)
    with pytest.raises(ProSlrOdError, match="UTC leap seconds"):
        run_pro_slr_od(problem, tmp_path / "out")
    assert not list(tmp_path.iterdir())
    control = validate_problem(_midnight_problem(2018, inferred=inferred))
    assert [control[key] for key in ("fit_count", "validation_count", "holdout_count")] == [8, 3, 3]


@pytest.mark.parametrize("inferred", [False, True])
def test_pooled_slr_rejects_leap_before_precise_timing(inferred: bool) -> None:
    from sim.pro_slr_od.pooled_forecast import PooledSlrOdError, _observations

    with pytest.raises(PooledSlrOdError, match="UTC leap seconds"):
        _observations(_midnight_problem(2017, inferred=inferred))
    rows, omitted = _observations(_midnight_problem(2018, inferred=inferred))
    assert not omitted
    assert [row["time_s"] for row in rows] == list(range(0, 1400, 100))


def test_slr_omitted_station_does_not_extend_arc_across_leap() -> None:
    from sim.pro_slr_od.pooled_forecast import _observations

    raw = _midnight_problem(2017, inferred=False).to_dict()
    del raw["crd_sha256"]
    raw["crd_text"] = raw["crd_text"].replace("H2 WETL", "H2 NONE").replace("H8\nH4", "H8\nH2 WETL 8834 01 01 3 ILRS\nH4")
    problem = ProSlrOdProblem.from_mapping(raw)
    assert validate_problem(problem)["measurement_count"] == 13
    rows, omitted = _observations(problem)
    assert len(rows) == 13
    assert [item["reason"] for item in omitted] == ["missing_station_metadata"]


@pytest.mark.parametrize("target", ["9207002 0000 08820", "7603901 0000 22195"])
def test_one_orbit_cannot_use_conflicting_crd_target_identifiers(target, tmp_path):
    from sim.dynamics.orbit.tle import parse_tle_lines
    from sim.estimation.slr_od import fit_ogp_mean_elements_to_slr_normal_points
    from sim.pro_tracking_od.continuous import normalize_rows

    raw = _midnight_problem(2018, inferred=False).to_dict()
    del raw["crd_sha256"]
    raw["crd_text"] = raw["crd_text"].replace("H8\nH4", f"H8\nH3 SECOND {target} 0 1 0\nH4")
    problem = ProSlrOdProblem.from_mapping(raw)
    with pytest.raises(ProSlrOdError, match="one SLR target"):
        validate_problem(problem)
    rows = _measurement_rows(_midnight_problem(2018, inferred=False))
    rows[0]["target_metadata"] = dict(rows[0]["target_metadata"], ilrs_id="9207002")
    with pytest.raises(ValueError, match="one SLR target"):
        normalize_rows([dict(row, kind="slr") for row in rows])
    with pytest.raises(ValueError, match="one SLR target"):
        fit_ogp_mean_elements_to_slr_normal_points(
            rows, template_elements=parse_tle_lines(problem.tle_line1, problem.tle_line2, require_checksum=False),
            object_id=problem.object_id, output_dir=tmp_path / "fit",
        )
    assert not (tmp_path / "fit").exists()

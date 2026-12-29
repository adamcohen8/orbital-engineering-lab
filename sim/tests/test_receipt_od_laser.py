"""Contract tests for the v1.6 standalone tracking-OD receipt adapters."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim.receipts import od_laser


def _source(tmp_path: Path, name: str, value: object | str) -> Path:
    path = tmp_path / name
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _continuous_problem(*, kind: str = "radio") -> dict:
    return {
        "schema": "oel.tracking_od_continuous.v1",
        "object_id": "SAT",
        "inertial_frame": "EME2000",
        "epoch_jd_utc": 2460000.5,
        "fit_through_s": 10.0,
        "closed_through_s": 20.0,
        "independent_measurements": True,
        "measurements": [{"kind": kind, "time_s": 0.0}],
    }


def test_methods_are_stable_and_unique() -> None:
    assert isinstance(od_laser.METHODS, tuple)
    assert od_laser.METHODS == ("slr", "slr_precision", "slr_pooled", "radiometric", "specialized_tracking")
    assert len(set(od_laser.METHODS)) == len(od_laser.METHODS)


def test_validate_requires_method_removed_and_resolved_regular_sources(tmp_path: Path) -> None:
    source = _source(tmp_path, "arc.np2", "not parsed during validation")
    od_laser.validate("slr", {}, {"observations": source})
    with pytest.raises(ValueError, match="exclude"):
        od_laser.validate("slr", {"method": "slr"}, {"observations": source})
    with pytest.raises(ValueError, match="one of"):
        od_laser.validate("unknown", {}, {"observations": source})


def test_validate_rejects_unknown_explicit_source_instead_of_falling_back(tmp_path: Path) -> None:
    source = _source(tmp_path, "tracking.json", {})
    with pytest.raises(ValueError, match="undeclared data source"):
        od_laser.validate("specialized_tracking", {"tracking": "missing"}, {"tracking": source})


def test_validate_pooled_requires_frozen_calibration_and_resources(tmp_path: Path) -> None:
    problem = _source(tmp_path, "problem.json", {"schema_version": "oel.pro_slr_od_problem.v1"})
    calibration = _source(tmp_path, "calibration.json", {})
    gravity = _source(tmp_path, "gravity.txt", "gravity")
    eop = _source(tmp_path, "earth_orientation.txt", "eop")
    sources = {"problem": problem, "calibration": calibration, "gravity": gravity, "earth_orientation": eop}
    od_laser.validate("slr_pooled", {}, sources)
    with pytest.raises(ValueError, match="gravity"):
        od_laser.validate("slr_pooled", {}, {"problem": problem, "calibration": calibration, "earth_orientation": eop})


def test_validate_pooled_requires_target_properties_for_lageos2(tmp_path: Path) -> None:
    problem = _source(
        tmp_path,
        "problem.json",
        {"schema_version": "oel.pro_slr_od_problem.v1", "object_id": "LAGEOS-2"},
    )
    calibration = _source(tmp_path, "calibration.json", {})
    gravity = _source(tmp_path, "gravity.txt", "gravity")
    eop = _source(tmp_path, "earth_orientation.txt", "eop")
    with pytest.raises(ValueError, match="target_properties"):
        od_laser.validate(
            "slr_pooled",
            {},
            {"problem": problem, "calibration": calibration, "gravity": gravity, "earth_orientation": eop},
        )


@pytest.mark.parametrize("file_source", [False, True])
def test_precision_center_of_mass_has_independent_source(tmp_path, monkeypatch, file_source):
    import hashlib

    from sim.pro_slr_od import precision_fit

    problem = SimpleNamespace(object_id="LAGEOS-1", crd_sha256="a" * 64)
    sources = {
        "problem": _source(tmp_path, "problem.json", {}),
        "earth_orientation": _source(tmp_path, "eop.txt", "eop"),
        "gravity": _source(tmp_path, "gravity.txt", "gravity"),
    }
    settings = {"problem": "problem", "precision": {"apply_station_tides": False}}
    row = {"station_id": "ABCD", "time_jd_utc": 2460000.5, "correction_flags": {}}
    monkeypatch.setattr(od_laser, "_load_slr_problem", lambda *_: problem)
    monkeypatch.setattr(precision_fit.pooled, "_observations", lambda _: ([dict(row)], []))
    monkeypatch.setattr(precision_fit, "fit_precision_slr_gls", lambda _, **kw: {"rows": kw["rows"]})
    monkeypatch.setattr(precision_fit, "write_precision_fit", lambda _, path: path)
    for index, offset in enumerate((-2.5e-7, 1.5e-7)):
        offsets = {"ABCD": offset}
        if file_source:
            source = _source(tmp_path, "offsets.json", {"offsets_km": offsets, "version": 1})
            sources["center_of_mass"] = source
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
        else:
            settings["center_of_mass_offsets_km"] = offsets
            expected = od_laser._digest_mapping(offsets)
        result, _ = od_laser._run_slr("slr_precision", settings, sources, tmp_path / str(index))
        corrections = result["rows"][0]["corrections"]
        assert corrections["center_of_mass"]["source_sha256"] == expected
        assert corrections["center_of_mass"]["one_way_equivalent_km"] == offset
        assert corrections["troposphere"]["source_sha256"] == problem.crd_sha256
        assert result["precision_rows_policy"]["crd_sha256"] == problem.crd_sha256


def test_validate_precision_binds_resources_and_rejects_free_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = _source(tmp_path, "problem.json", {"schema_version": "oel.pro_slr_od_problem.v1"})
    gravity = _source(tmp_path, "gravity.txt", "gravity")
    eop = _source(tmp_path, "earth_orientation.txt", "eop")
    sources = {"problem": problem, "gravity": gravity, "earth_orientation": eop}
    monkeypatch.setattr(od_laser, "_load_slr_problem", lambda *_args: SimpleNamespace(object_id="LAGEOS-1"))
    od_laser.validate(
        "slr_precision",
        {"problem": "problem", "gravity": "gravity", "earth_orientation": "earth_orientation"},
        sources,
    )
    with pytest.raises(ValueError, match="unknown slr_precision setting"):
        od_laser.validate(
            "slr_precision",
            {
                "problem": "problem",
                "gravity": "gravity",
                "earth_orientation": "earth_orientation",
                "force_model": "360x360",
            },
            sources,
        )
    with pytest.raises(ValueError, match="earth-orientation"):
        od_laser.validate(
            "slr_precision", {"problem": "problem", "gravity": "gravity"}, {"problem": problem, "gravity": gravity}
        )


def test_run_emits_json_ready_slr_evidence_without_private_packets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path, "arc.np2", "source")
    residual_csv = tmp_path / "residuals.csv"
    residual_csv.write_text("measurement_id,partition,residual_m\nA,fit,0.2\nB,holdout,0.4\n", encoding="utf-8")

    def fake_slr(method, settings, sources, output):
        assert method == "slr"
        # The adapter's output root is the requested destination; emulate the
        # existing solver's artifact tree without importing private evidence.
        target = output / "solver"
        target.mkdir(parents=True, exist_ok=True)
        (target / "slr_normal_point_residuals.csv").write_bytes(residual_csv.read_bytes())
        return {
            "schema_version": "oel.pro_slr_od_evidence.v1",
            "batch_summary": {"solver": {"parameter_order": ["mean_motion"], "parameter_covariance_native": [[0.25]]}},
            "holdout_predictions": [{"measurement_id": "B", "innovation": [0.4], "nis": 1.0}],
        }, {"mode": "none", "learned": False}

    monkeypatch.setattr(od_laser, "_run_slr", fake_slr)
    result = od_laser.run("slr", {}, {"observations": source}, tmp_path / "run")
    assert result["schema"] == od_laser.SCHEMA
    assert result["method"] == "slr"
    assert result["covariance"]["matrix"] == [[0.25]]
    assert result["holdout"][0]["measurement_id"] == "B"
    json.dumps(result, allow_nan=False)
    saved = json.loads((tmp_path / "run" / "od_receipt.json").read_text(encoding="utf-8"))
    assert saved["sources"]["observations"]["sha256"]


def test_run_emits_precision_slr_holdout_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _source(tmp_path, "problem.json", {"schema_version": "oel.pro_slr_od_problem.v1"})
    gravity = _source(tmp_path, "gravity.txt", "gravity")
    eop = _source(tmp_path, "earth_orientation.txt", "eop")
    sources = {"problem": problem, "gravity": gravity, "earth_orientation": eop}
    monkeypatch.setattr(od_laser, "_load_slr_problem", lambda *_args: SimpleNamespace(object_id="LAGEOS-1"))

    def fake_slr(method, settings, source_map, output):
        assert method == "slr_precision"
        return {
            "schema": "oel.pro_slr_od_precision_fit.v1",
            "fit_count": 8,
            "holdout_count": 2,
            "score": {"sample_ids": ["h0", "h1"], "marginal_z": [0.2, -0.4], "whitened_innovations": [0.1, -0.3]},
            "covariance_km2": [[1.0, 0.1], [0.1, 1.2]],
        }, {"mode": "precision_slr_gls", "learned": False}

    monkeypatch.setattr(od_laser, "_run_slr", fake_slr)
    result = od_laser.run(
        "slr_precision",
        {"problem": "problem", "gravity": "gravity", "earth_orientation": "earth_orientation"},
        sources,
        tmp_path / "run",
    )
    assert result["method"] == "slr_precision"
    assert result["holdout"][1]["measurement_id"] == "h1"
    assert result["covariance"]["joint"] is True
    json.dumps(result, allow_nan=False)


def test_run_radiometric_routes_native_radio_problem_and_retains_covariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path, "radio.json", _continuous_problem())

    def fake_tracking(method, settings, sources, output):
        assert method == "radiometric"
        return {
            "workflow_schema": "oel.tracking_od_continuous.v1",
            "records": [{"filtered_covariance": [[1.0, 0.0], [0.0, 2.0]]}],
            "measurement_evidence": {
                "prior": [{"measurement_id": "r0", "innovation": [0.1], "covariance": [[0.2]]}],
                "holdout": [{"measurement_id": "r1", "innovation": [0.3], "covariance": [[0.4]]}],
            },
            "holdout": [{"measurement_id": "r1", "innovation": [0.3], "nis": 0.2}],
        }

    monkeypatch.setattr(od_laser, "_run_tracking", fake_tracking)
    result = od_laser.run("radiometric", {}, {"radiometric": source}, tmp_path / "radio-run")
    assert result["residuals"][0]["partition"] == "prior"
    assert result["holdout"][0]["measurement_id"] == "r1"
    assert result["covariance"]["matrix"] == [[1.0, 0.0], [0.0, 2.0]]
    json.dumps(result, allow_nan=False)


def test_specialized_tracking_accepts_pro_problem_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source(
        tmp_path,
        "optical.json",
        {"schema_version": "oel.pro_tracking_od_problem.v1", "measurement_model": "optical_ra_dec"},
    )
    called = {}

    def fake_tracking(method, settings, sources, output):
        called["method"] = method
        return {"holdout_predictions": [{"measurement_id": "o1", "innovation": [0.0]}]}

    monkeypatch.setattr(od_laser, "_run_tracking", fake_tracking)
    result = od_laser.run("specialized_tracking", {}, {"tracking": source}, tmp_path / "specialized")
    assert called["method"] == "specialized_tracking"
    assert result["holdout"][0]["measurement_id"] == "o1"

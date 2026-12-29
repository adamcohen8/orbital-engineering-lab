from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.epoch import datetime_to_julian_date
from sim.pro_slr_od import ProSlrOdProblem, SlrPooledCovariance
from sim.pro_slr_od.covariance_calibration import COMPONENT_NAMES
from sim.pro_slr_od.pooled_forecast import _condition, _enforce_training_boundary, _mask_reserved, _verify_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples/tracking_od/synthetic_problem.json"


def _model() -> SlrPooledCovariance:
    return SlrPooledCovariance.from_mapping(
        {
            "schema": "oel.slr_pooled_covariance.v1",
            "application": "joint_conditional_gls_v1",
            "scales": [4.0, 2.0, 0.5, 1.5, 2.0, 3.0],
            "training_sha256": "a" * 64,
            "training_days": ["2025-01-02", "2025-01-05"],
            "policy": "frozen joint GLS test model",
        }
    )


def test_frozen_model_round_trips_with_explicit_joint_application() -> None:
    model = _model()
    assert SlrPooledCovariance.from_mapping(model.to_mapping()) == model
    assert (
        model.digest
        == hashlib.sha256(json.dumps(model.to_mapping(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    )
    assert model.component_scales == dict(zip(COMPONENT_NAMES, model.scales, strict=True))
    assert model.process_spectral_density((1.0, 2.0, 3.0)) == (2.0, 4.0, 6.0)
    assert not hasattr(model, "diagonal_measurement_variance_km2")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"scales": [1.0] * 5}, "positive finite"),
        ({"scales": [1.0] * 6, "application": "diagonal_sequential_v1"}, "application"),
        ({"training_sha256": "A" * 64}, "lowercase"),
        ({"training_days": ["2025-01-02", "2025-01-02"]}, "unique"),
    ],
)
def test_frozen_model_rejects_ambiguous_or_invalid_contract(change: dict, message: str) -> None:
    raw = _model().to_mapping()
    raw.update(change)
    with pytest.raises(ValueError, match=message):
        SlrPooledCovariance.from_mapping(raw)


def test_legacy_problem_has_no_calibration_field() -> None:
    problem = ProSlrOdProblem.from_json(EXAMPLE)
    assert not hasattr(problem, "covariance_calibration")
    assert "covariance_calibration" not in problem.to_dict()["measurement"]


def test_condition_retains_full_cross_time_covariance() -> None:
    # One fit row and two future rows.  The off-diagonal fit/future and
    # future/future terms change the conditional covariance; a diagonal-only
    # adapter would produce a different result.
    design = np.array([[1.0], [1.0], [1.0]])
    covariance = np.array(
        [
            [4.0, 1.0, 0.5],
            [1.0, 3.0, 1.2],
            [0.5, 1.2, 2.0],
        ]
    )
    delta, correction, forecast = _condition(design, covariance, np.array([2.0]))
    assert delta.shape == (1,)
    assert correction.shape == (2,)
    assert forecast.shape == (2, 2)
    assert forecast[0, 1] > 0.0
    assert np.allclose(forecast, forecast.T)
    np.linalg.cholesky(forecast)


def test_mask_reserved_preserves_geometry_but_hides_ranges() -> None:
    fit = [{"measurement_id": "fit", "observed_time_of_flight_s": 0.05, "time_s": 0.0}]
    future = [{"measurement_id": "future", "observed_time_of_flight_s": 0.06, "time_s": 1.0}]
    masked = _mask_reserved(fit, future)
    assert masked[0] == fit[0]
    assert masked[1]["measurement_id"] == "future"
    assert masked[1]["time_s"] == 1.0
    assert masked[1]["observed_time_of_flight_s"] == 0.1
    assert masked[1]["observed_two_way_range_km"] == pytest.approx(0.05 * 299792.458)


def test_training_boundary_rejects_rows_from_frozen_fit_days() -> None:
    future = datetime_to_julian_date(datetime(2026, 7, 1, tzinfo=timezone.utc))
    result = _enforce_training_boundary([{"time_jd_utc": future}], _model())
    assert result["passed"] is True
    training = datetime_to_julian_date(datetime(2025, 1, 5, tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="training cutoff"):
        _enforce_training_boundary([{"time_jd_utc": training}], _model())


def test_training_boundary_resolves_offsets_around_midnight() -> None:
    midnight = datetime_to_julian_date(datetime(2025, 1, 6, tzinfo=timezone.utc))
    row = {"time_jd_utc": midnight, "epoch_offset_s": -2e-6}
    with pytest.raises(ValueError, match="training cutoff"):
        _enforce_training_boundary([row], _model())
    assert _enforce_training_boundary([dict(row, epoch_offset_s=2e-6)], _model())["passed"]


def test_manifest_verification_detects_tampering(tmp_path: Path) -> None:
    names = (
        "pooled_normalized_problem.json",
        "pooled_calibration.json",
        "pooled_forecast.json",
        "pooled_score.json",
        "gravity.txt",
        "earth_orientation.txt",
    )
    receipts = []
    for name in names:
        content = name.encode()
        (tmp_path / name).write_bytes(content)
        receipts.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    manifest = {
        "schema_version": "oel.pro_slr_od_pooled_manifest.v1",
        "status": "complete",
        "problem_sha256": "a" * 64,
        "calibration_digest": "b" * 64,
        "forecast_sha256": receipts[2]["sha256"],
        "score_sha256": receipts[3]["sha256"],
        "files": receipts,
    }
    assert set(_verify_manifest(tmp_path, manifest)) == set(names)
    (tmp_path / "pooled_score.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="receipt mismatch"):
        _verify_manifest(tmp_path, manifest)


def test_force_properties_preserve_identity_and_do_not_reuse_lageos1_properties():
    from types import SimpleNamespace

    from sim.pro_slr_od.pooled_forecast import PooledSlrOdError, _force_properties

    p = SimpleNamespace(object_id="LAGEOS-2", tle_line1="1 22195U", tle_line2="2 22195 ")
    with pytest.raises(PooledSlrOdError, match="target_properties"):
        _force_properties(p, None)
    data = dict(area_m2=0.3, cr=1.1, mass_kg=410.0)
    assert _force_properties(p, data) == data
    for v in (True, -1, float("nan"), "0"):
        with pytest.raises(PooledSlrOdError, match="finite"):
            _force_properties(p, dict(data, cr=v))
    p.object_id = "LARES-1"
    with pytest.raises(PooledSlrOdError, match="catalog"):
        _force_properties(p, data)


def test_tracking_can_import_before_pooled_solver_in_clean_interpreter():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from sim.estimation.tracking_measurements import TrackingMeasurementModel; "
            "from sim.pro_slr_od import run_pooled_slr_forecast",
        ],
        check=True,
    )


def test_scale_only_postfit_increments_and_keep_legacy_identity():
    from sim.pro_slr_od.pooled_forecast import scale_forecast_process

    future = np.array([[1.0, 0.5], [0.5, 2.0]])
    fixed = np.array([[2.0, -0.2], [-0.2, 1.0]])
    np.testing.assert_allclose(scale_forecast_process(fixed + future, future, 0.25), fixed + 0.25 * future)
    np.testing.assert_allclose(scale_forecast_process(fixed + future, future, 0.0), fixed)
    with pytest.raises(ValueError):
        scale_forecast_process(fixed, 2 * future, 0.25)
    old = _model()
    assert "forecast_process_multiplier" not in old.to_mapping()
    for value in (-1, 0, True, None, np.inf):
        with pytest.raises(ValueError, match="forecast_process_multiplier"):
            SlrPooledCovariance.from_mapping(dict(old.to_mapping(), forecast_process_multiplier=value))
    calibrated = SlrPooledCovariance.from_mapping(dict(old.to_mapping(), forecast_process_multiplier=0.1))
    assert calibrated.digest != old.digest
    assert SlrPooledCovariance.from_mapping(calibrated.to_mapping()) == calibrated


def test_pooled_replay_preserves_old_station_policy_and_rejects_wheel_drift():
    from sim.pro_slr_od.pooled_forecast import PooledSlrOdError, _replay_backend

    model = {"force": {"numeric_backend": "python"}, "measurement": {}}
    assert _replay_backend({"equation_model": model}) == ("python", True)
    from sim.numeric_backend import DEFAULT_RUST, orbit_binary_identity, stage_receipt

    stage = stage_receipt("pooled_slr.orbit", None, "rust", [], binary=orbit_binary_identity())
    model["force"] = {"numeric_backend": "rust", "numeric_stage": stage}
    model["measurement"]["station_epoch"] = "jd_plus_seconds.v1"
    assert _replay_backend({"equation_model": model})[0] is DEFAULT_RUST
    for invalid in ({}, {"measurement": []}, {**model, "force": {"numeric_backend": "rust"}},
                    {**model, "force": {**model["force"], "numeric_stage": dict(stage, requested="python")}}):
        with pytest.raises(PooledSlrOdError, match="implementation"):
            _replay_backend({"equation_model": invalid})
    stage["binary"] = {}
    with pytest.raises(PooledSlrOdError, match="implementation"):
        _replay_backend({"equation_model": model})

from __future__ import annotations

import numpy as np
import pytest

from sim.pro_slr_od.forecast_calibration import (
    CALIBRATION_APPLICATION,
    LARES_COMPONENTS,
    LARES_SCHEMA,
    SESSION_COMPONENTS,
    SESSION_SCHEMA,
    SlrForecastCalibrationError,
    apply_forecast_calibration,
    fit_lares_forecast_calibration,
    fit_slr_session_calibration,
    score_forecast_calibration,
)


def _components(rng: np.random.Generator, count: int, number: int) -> np.ndarray:
    parts = []
    for index in range(number):
        matrix = rng.normal(size=(count, count))
        part = matrix @ matrix.T + (0.2 + 0.1 * index) * np.eye(count)
        parts.append((part + part.T) * 0.5)
    return np.asarray(parts)


def _session_blocks(count: int = 18) -> list[dict]:
    rng = np.random.default_rng(160601)
    blocks = []
    for index in range(count):
        dimension = 4
        parts = _components(rng, dimension, len(SESSION_COMPONENTS))
        error = rng.multivariate_normal(np.zeros(dimension), parts.sum(axis=0))
        day = f"2026-01-{index + 1:02d}"
        blocks.append(
            {
                "day": day,
                "difference_m": error.tolist(),
                "sample_ids": [f"{day}-{item}" for item in range(dimension)],
                "covariance_m2": parts.sum(axis=0).tolist(),
                "components_m2": parts.tolist(),
            }
        )
    return blocks


def _lares_blocks(count: int = 18) -> list[dict]:
    rng = np.random.default_rng(160602)
    blocks = []
    for index in range(count):
        dimension = 3
        parts = _components(rng, dimension, len(LARES_COMPONENTS))
        error = rng.multivariate_normal(np.zeros(dimension), parts.sum(axis=0))
        day = f"2026-02-{index + 1:02d}"
        blocks.append(
            {
                "day": day,
                "difference_m": error.tolist(),
                "sample_ids": [f"{day}-{item}" for item in range(dimension)],
                "covariance_m2": parts.sum(axis=0).tolist(),
                "components_m2": parts.tolist(),
            }
        )
    return blocks


def test_session_fit_round_trip_and_future_application() -> None:
    training = _session_blocks()
    model = fit_slr_session_calibration(training, spacecraft="LAGEOS-1")
    mapping = model.to_mapping()
    assert mapping["schema"] == SESSION_SCHEMA
    assert mapping["application"] == CALIBRATION_APPLICATION
    assert np.all(np.asarray(mapping["weights"]) > 0)
    assert model.covariance_multiplier > 1.0
    assert type(model).from_mapping(mapping) == model

    confirmation = _session_blocks(2)
    confirmation[0]["day"] = "2026-03-01"
    confirmation[1]["day"] = "2026-03-02"
    packet = {"spacecraft": "LAGEOS-1", "scheduled_days": [x["day"] for x in confirmation], "blocks": confirmation}
    applied = apply_forecast_calibration(packet, model)
    assert applied["calibration_digest"] == model.digest
    assert applied["blocks"][0]["covariance_m2"] != confirmation[0]["covariance_m2"]
    report = score_forecast_calibration(packet, model)
    assert report["status"] == "descriptive_consistency_report"
    assert report["scored"] == 2
    assert report["calibration_digest"] == model.digest


def test_lares_components_and_student_tail_round_trip() -> None:
    training = _lares_blocks()
    model = fit_lares_forecast_calibration(training)
    assert model.to_mapping()["schema"] == LARES_SCHEMA
    assert type(model).from_mapping(model.to_mapping()) == model
    later = _lares_blocks(3)
    for index, block in enumerate(later):
        block["day"] = f"2026-03-{index + 1:02d}"
    packet = {"spacecraft": "LARES-1", "scheduled_days": [x["day"] for x in later], "blocks": later}
    applied = apply_forecast_calibration(packet, model)
    assert all("calibration_digest" in block for block in applied["blocks"])
    report = score_forecast_calibration(packet, model)
    assert report["scored"] == 3
    assert report["degrees_of_freedom"] == 9
    assert np.isfinite(report["nis_per_dof"])


@pytest.mark.parametrize("field", ["training_days", "component_names", "weights"])
def test_calibration_rejects_tampered_fields(field: str) -> None:
    model = fit_slr_session_calibration(_session_blocks(), spacecraft="LAGEOS-1")
    mapping = model.to_mapping()
    if field == "training_days":
        mapping[field] = ["2026-01-01", "2026-01-01"]
    elif field == "component_names":
        mapping[field] = list(reversed(mapping[field]))
    else:
        mapping[field] = mapping[field][:-1]
    with pytest.raises(SlrForecastCalibrationError):
        type(model).from_mapping(mapping)


def test_confirmation_cannot_overlap_training_or_change_spacecraft() -> None:
    model = fit_slr_session_calibration(_session_blocks(), spacecraft="LAGEOS-1")
    block = _session_blocks(1)[0]
    packet = {"spacecraft": "LAGEOS-1", "scheduled_days": [block["day"]], "blocks": [block]}
    with pytest.raises(SlrForecastCalibrationError, match="overlaps"):
        apply_forecast_calibration(packet, model)
    block["day"] = "2026-03-01"
    packet["scheduled_days"] = [block["day"]]
    packet["spacecraft"] = "LARES-1"
    with pytest.raises(SlrForecastCalibrationError, match="spacecraft"):
        apply_forecast_calibration(packet, model)


def test_base_only_block_is_supported_for_application() -> None:
    model = fit_slr_session_calibration(_session_blocks(), spacecraft="LAGEOS-1")
    base = _session_blocks(1)[0]
    base.pop("components_m2")
    base["sample_ids"] = ["single-0", "single-1", "single-2", "single-3"]
    base["day"] = "2026-04-01"
    packet = {"spacecraft": "LAGEOS-1", "scheduled_days": [base["day"]], "blocks": [base]}
    result = apply_forecast_calibration(packet, model)
    assert np.asarray(result["blocks"][0]["covariance_m2"]).shape == (4, 4)


def test_session_calibration_accepts_simultaneous_samples_and_binds_schedule() -> None:
    model = fit_slr_session_calibration(_session_blocks(), spacecraft="LAGEOS-1")
    block = _session_blocks(1)[0]
    block["day"] = "2026-04-01"
    block.pop("components_m2")
    block["stations"] = ["A", "B", "A", "B"]
    block["sessions"] = ["session", "session", "session", "session"]
    block["times_s"] = [0.0, 0.0, 1.0, 1.0]
    packet = {"spacecraft": "LAGEOS-1", "scheduled_days": [block["day"]], "blocks": [block]}
    result = apply_forecast_calibration(packet, model)
    assert np.asarray(result["blocks"][0]["covariance_m2"]).shape == (4, 4)

    packet["scheduled_days"] = ["2026-04-02"]
    with pytest.raises(SlrForecastCalibrationError, match="scheduled_days"):
        apply_forecast_calibration(packet, model)

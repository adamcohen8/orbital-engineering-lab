"""Public receipt and precision-forecast bridge tests for receiver calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim.receipts.od_receiver_calibration import (
    METHODS,
    SCHEMA,
    apply_receiver_calibration_forecast,
    run,
    validate,
)


def _rows(*, source: str = "mission-receiver-v1", count: int = 24, start: int = 100) -> dict:
    records = []
    for index in range(count):
        x0 = float(index)
        x1 = float((index * index) % 13)
        records.append(
            {
                "issue_id": f"dev-{index:02d}",
                "issue_time_s": float((start + index) * 86_400),
                "proxy": [x0, x1],
                "target_error": [0.2 * x0 + 0.01 * x1, -0.1 * x1 + 0.02 * x0],
            }
        )
    return {"schema": "test.receiver-history.v1", "source": source, "records": records}


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def test_receipt_fit_is_source_bound_and_serializable(tmp_path: Path) -> None:
    source = _write(tmp_path / "development.json", _rows())
    settings = {
        "mode": "fit",
        "records_source": "development",
        "minimum_records": 10,
        "residual_estimator": "sample",
    }
    assert METHODS == ("receiver_calibration",)
    validate("receiver_calibration", settings, {"development": source})
    result = run("receiver_calibration", settings, {"development": source}, tmp_path / "fit")

    assert result["schema"] == SCHEMA
    assert result["owner"] == "sim.estimation.receiver_calibration"
    assert result["source_binding"] == "mission-receiver-v1"
    assert result["model_sha256"] == result["model"]["sha256"]
    assert (tmp_path / "fit" / "receiver_calibration.json").is_file()
    assert (tmp_path / "fit" / "receiver_calibration_receipt.json").is_file()


def test_receipt_normalizes_retained_predictor_packet_with_position_transform(tmp_path: Path) -> None:
    records = {}
    rng = np.random.default_rng(1606)
    for index in range(45):
        state = [float(index), float(index * index % 17), float(index + 2), 7.0, 1.0, 0.1]
        daily = []
        for horizon in (0, 1, 2):
            daily.append(
                [
                    value + 0.1 * (horizon + 1) + 0.001 * (((index + 1) * (horizon + 2) * (component + 3)) % 19)
                    for component, value in enumerate(state)
                ]
            )
        records[f"day-{index:02d}"] = {
            "status": "scored",
            "predictors": {
                "issue": float((100 + index) * 86_400),
                "state": state,
                "forecast24": [
                    value + 0.05 + 0.002 * (((index + 2) * (component + 5)) % 23)
                    for component, value in enumerate(state)
                ],
                "daily": daily,
            },
            "errors_m": (0.2 + 0.01 * index + rng.normal(0.0, 0.1, 18)).tolist(),
        }
    source = _write(tmp_path / "retained.json", {"source": "retained-v1", "records": records})
    result = run(
        "receiver_calibration",
        {
            "mode": "fit",
            "records_source": "retained",
            "transform": "position_error",
            "minimum_records": 10,
        },
        {"retained": source},
        tmp_path / "retained-fit",
    )
    assert len(result["model"]["training_issue_ids"]) == 42
    assert len(result["model"]["residual_mean"]) == 18


def test_receipt_apply_uses_frozen_model_and_matured_history(tmp_path: Path) -> None:
    development = _write(tmp_path / "development.json", _rows())
    run(
        "receiver_calibration",
        {"mode": "fit", "records_source": "development", "minimum_records": 10},
        {"development": development},
        tmp_path / "fit",
    )
    history = {
        "source": "mission-receiver-v1",
        "records": [
            {
                "issue_id": "eval-00",
                "issue_time_s": 200 * 86_400.0,
                "proxy": [3.0, 4.0],
            },
            {
                "issue_id": "eval-01",
                "issue_time_s": 201 * 86_400.0,
                "proxy": [4.0, 5.0],
            },
        ],
    }
    history_path = _write(tmp_path / "history.json", history)
    model_path = tmp_path / "fit" / "receiver_calibration.json"
    settings = {
        "mode": "apply",
        "model_source": "model",
        "history_source": "history",
        "source_id": "mission-receiver-v1",
    }
    result = run("receiver_calibration", settings, {"model": model_path, "history": history_path}, tmp_path / "apply")
    assert len(result["forecasts"]["forecasts"]) == 2
    assert result["forecasts"]["source"] == "mission-receiver-v1"
    assert result["forecasts"]["forecasts"][0]["proxy_count"] == 1


def test_precision_bridge_rejects_future_history_and_source_mismatch(tmp_path: Path) -> None:
    source = _write(tmp_path / "development.json", _rows())
    result = run(
        "receiver_calibration",
        {"mode": "fit", "records_source": "development", "minimum_records": 10},
        {"development": source},
        tmp_path / "fit",
    )
    model = result["model"]
    origin = 200 * 86_400.0
    current = {"issue_id": "eval-00", "issue_time_s": origin, "proxy": [3.0, 4.0]}
    future = {"issue_id": "eval-01", "issue_time_s": origin + 86_400.0, "proxy": [4.0, 5.0]}
    forecast = {"forecast_origin_s": origin, "times_s": [origin + 3_600.0]}
    attached = apply_receiver_calibration_forecast(
        forecast,
        model,
        [current],
        source="mission-receiver-v1",
        issue_id="eval-00",
    )
    assert attached["receiver_calibration"]["causal"] is True
    assert attached["receiver_calibration"]["model_sha256"] == result["model_sha256"]
    with pytest.raises(ValueError, match="future"):
        apply_receiver_calibration_forecast(
            forecast,
            model,
            [current, future],
            source="mission-receiver-v1",
            issue_id="eval-00",
        )
    with pytest.raises(ValueError, match="source"):
        apply_receiver_calibration_forecast(
            forecast,
            model,
            [current],
            source="other-archive",
            issue_id="eval-00",
        )


def test_adapter_rejects_unknown_fields_and_embedded_method(tmp_path: Path) -> None:
    source = _write(tmp_path / "development.json", _rows())
    with pytest.raises(ValueError, match="unknown"):
        validate(
            "receiver_calibration",
            {"records_source": "development", "not_a_setting": True},
            {"development": source},
        )
    with pytest.raises(ValueError, match="exclude"):
        validate(
            "receiver_calibration",
            {"method": "receiver_calibration", "records_source": "development"},
            {"development": source},
        )

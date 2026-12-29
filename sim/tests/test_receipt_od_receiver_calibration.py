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


@pytest.mark.parametrize("horizon", [1.5, True])
def test_receipt_rejects_inexact_horizon_for_precomputed_proxies(horizon):
    settings = {"mode": "fit", "records_data": _rows(), "horizon_days": [horizon]}
    with pytest.raises(ValueError, match="horizon_days"):
        validate("receiver_calibration", settings, {})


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
    for packet in (forecast, {"times_s": forecast["times_s"]}):
        matched = apply_receiver_calibration_forecast(
            packet, model, [current], issue_id="eval-00", issue_time_s=origin
        )
        assert matched["receiver_calibration"] == attached["receiver_calibration"]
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


def test_raw_receiver_history_uses_frozen_maturity_grid(tmp_path: Path) -> None:
    from sim.estimation.receiver_calibration import fit_causal_receiver_calibration

    model = fit_causal_receiver_calibration(_rows()["records"], horizon_days=(2,), time_step_s=3600.0)
    origin = 200 * 86_400.0
    forecast = {"forecast_origin_s": origin, "times_s": [origin + 3600], "issue_id": "now"}
    prior = {"issue_id": "prior", "issue_time_s": origin - 7200}
    current = {"issue_id": "now", "issue_time_s": origin}
    raw = [
        {**prior, "state": [5, 6], "forecasts": {"2": [10, 12]}},
        {**current, "state": [7, 8], "forecasts": {}},
    ]
    mature = [{**prior, "proxy": None}, {**current, "proxy": [3, 4]}]
    expected = apply_receiver_calibration_forecast(forecast, model, mature)
    assert expected["receiver_calibration"]["proxy_count"] == 1
    assert apply_receiver_calibration_forecast(forecast, model, raw) == expected

    settings = {"mode": "apply", "model_data": model.to_mapping(), "history_data": raw}
    result = run("receiver_calibration", settings, {}, tmp_path / "apply")
    assert result["forecasts"]["forecasts"][-1]["mean"] == expected["receiver_calibration"]["mean"]
    for key, value in (("horizon_days", [1]), ("time_step_s", 86400)):
        with pytest.raises(ValueError, match=key):
            validate("receiver_calibration", {**settings, key: value}, {})


def test_receiver_issue_override_cannot_admit_future_history() -> None:
    from sim.estimation.receiver_calibration import fit_causal_receiver_calibration

    model = fit_causal_receiver_calibration(_rows()["records"])
    origin = 200 * 86_400.0
    forecast = {"forecast_origin_s": origin, "times_s": [origin + 3600], "issue_id": "now"}
    future = {"issue_id": "now", "issue_time_s": origin + 1800, "proxy": [3, 4]}
    with pytest.raises(ValueError, match="forecast_origin_s"):
        apply_receiver_calibration_forecast(forecast, model, [future], issue_time_s=origin + 1800)


@pytest.mark.parametrize("inline", [True, False])
def test_fit_and_predict_splits_only_the_original_archive(tmp_path: Path, inline: bool) -> None:
    archive = _rows()
    rows = archive["records"]
    settings = {"mode": "fit_and_predict", "fit_until_s": rows[15]["issue_time_s"]}
    if inline:
        settings["records_data"] = archive
        sources = {}
    else:
        settings["records_source"] = "archive"
        sources = {"archive": _write(tmp_path / "archive.json", archive)}
    result = run("receiver_calibration", settings, sources, tmp_path / "combined")
    # Three additional issue days are purged after the 16 fitted rows.
    predictions = result["forecasts"]["forecasts"]
    assert [row["issue_id"] for row in predictions] == [row["issue_id"] for row in rows[19:]]
    assert predictions[0]["proxy_count"] == 1

    # A separately supplied history with the same source binding is independent.
    with pytest.raises(ValueError, match="overlaps frozen training IDs"):
        run("receiver_calibration", dict(settings, history_data=_rows()), sources, tmp_path / "overlap")

    rows[-1]["issue_id"] = rows[0]["issue_id"]
    with pytest.raises(ValueError, match="overlaps frozen training IDs"):
        run("receiver_calibration", dict(settings, records_data=archive), {}, tmp_path / "reused-id")


def test_fit_and_predict_needs_labels_only_for_fitting_and_excludes_rejected_rows(tmp_path: Path) -> None:
    archive = _rows()
    rows = archive["records"]
    settings = {"mode": "fit_and_predict", "fit_until_s": rows[15]["issue_time_s"], "records_data": archive}
    for row in rows[16:]:
        del row["target_error"]
    rows[19].update(status="rejected", proxy=[1.0e6, 1.0e6])
    result = run("receiver_calibration", settings, {}, tmp_path / "combined")
    predictions = result["forecasts"]["forecasts"]
    assert [row["issue_id"] for row in predictions] == [row["issue_id"] for row in rows[20:]]
    assert predictions[0]["proxy_count"] == 1
    del rows[15]["target_error"]
    with pytest.raises(ValueError, match="target_error"):
        validate("receiver_calibration", settings, {})


@pytest.mark.parametrize("mode", ["fit_and_predict", "apply"])
@pytest.mark.parametrize("history", ["inline", "file", "selector"])
def test_null_prediction_history_never_falls_back_to_other_rows(tmp_path, mode, history):
    from sim.estimation.receiver_calibration import fit_causal_receiver_calibration

    archive = _rows()
    rows = archive["records"]
    if mode == "fit_and_predict":
        settings = {"mode": mode, "fit_until_s": rows[15]["issue_time_s"], "records_data": archive}
    else:
        model = fit_causal_receiver_calibration(rows[:16], source=archive["source"])
        settings = {"mode": mode, "model_data": model.to_mapping(), "records_data": {**archive, "records": rows[19:]}}
    sources = {}
    if history == "inline":
        settings["history_data"] = None
    elif history == "file":
        settings["history_source"] = "forecast"
        sources["forecast"] = _write(tmp_path / "forecast.json", None)
    else:
        settings["history_source"] = None
    output = tmp_path / "combined"
    with pytest.raises(ValueError, match="prediction history cannot be null"):
        validate("receiver_calibration", settings, sources)
    with pytest.raises(ValueError, match="prediction history cannot be null"):
        run("receiver_calibration", settings, sources, output)
    assert not (output / "receiver_calibration_receipt.json").exists()

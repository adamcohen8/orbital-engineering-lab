from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.pro_slr_od.forecast_calibration import SESSION_COMPONENTS
from sim.receipts.od_laser_calibration import (
    METHODS,
    SCHEMA,
    LaserCalibrationReceiptError,
    run,
    validate,
)


def _blocks(count: int, start: str) -> list[dict]:
    rng = np.random.default_rng(160603)
    parts = []
    for block_index in range(count):
        component_matrices = []
        for component_index in range(len(SESSION_COMPONENTS)):
            matrix = rng.normal(size=(3, 3))
            component_matrices.append((matrix @ matrix.T + (0.2 + 0.1 * component_index) * np.eye(3)).tolist())
        parts = np.asarray(component_matrices)
        day = f"{start}{block_index + 1:02d}"
        error = rng.multivariate_normal(np.zeros(3), parts.sum(axis=0))
        yield {
            "day": day,
            "difference_m": error.tolist(),
            "sample_ids": [f"{day}-{index}" for index in range(3)],
            "covariance_m2": parts.sum(axis=0).tolist(),
            "components_m2": parts.tolist(),
        }


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_fit_apply_receipt_contains_frozen_calibration_and_quality(tmp_path: Path) -> None:
    training = list(_blocks(12, "2026-01-"))
    confirmation = list(_blocks(2, "2026-03-"))
    training_path = _write(tmp_path / "training.json", {"spacecraft": "LAGEOS-1", "blocks": training})
    confirmation_path = _write(
        tmp_path / "confirmation.json",
        {
            "spacecraft": "LAGEOS-1",
            "scheduled_days": [row["day"] for row in confirmation] + ["2026-03-03"],
            "blocks": confirmation,
        },
    )
    settings = {
        "operation": "fit_apply",
        "policy": "session",
        "spacecraft": "LAGEOS-1",
        "training_source": "development",
        "confirmation_source": "confirmation",
    }
    sources = {"development": training_path, "confirmation": confirmation_path}
    validate(METHODS[0], settings, sources)
    result = run(METHODS[0], settings, sources, tmp_path / "receipt")
    assert result["schema"] == SCHEMA
    assert result["status"] == "complete"
    assert result["calibration"]["training_days"] == [row["day"] for row in training]
    assert result["fit"]["count"] == 12
    assert result["holdout"]["count"] == 2
    assert result["quality"]["scored"] == 2
    assert result["scientific_evidence"]["confirmation_scheduled_day_count"] == 3
    assert result["forecast_artifact"]["path"] == "forecast_packet.json"
    assert (tmp_path / "receipt" / "forecast_packet.json").is_file()
    assert result["scientific_evidence"]["future_data_used_in_fit"] is False
    assert Path(result["receipt_path"]).is_file()


def test_fit_requires_the_declared_training_source(tmp_path: Path) -> None:
    settings = {"operation": "fit", "policy": "session", "training_source": "missing"}
    with np.testing.assert_raises(LaserCalibrationReceiptError):
        validate(METHODS[0], settings, {"other": tmp_path / "other.json"})

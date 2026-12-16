"""Opt-in GNSS signal-quality covariance and weighting contracts."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.gnss_measurements import acquire
from sim.estimation.gnss_od import recover
from sim.estimation.receiver_quality import GNSSSignalQualityModel

_FIXTURE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/spaceborne_gnss.py"))


def _signals(*quality):
    return [{"native": {"S2W": {"value": value}}} for value in quality]


def test_forecast_covariance_scales_existing_correlation_and_adds_common_term():
    model = GNSSSignalQualityModel(
        baseline_multiplier=2.0,
        shared_variance_m2=3.0,
        band_variances_m2=(5.0, 7.0, 11.0, 13.0),
        bin_edges_dbhz=(20.0, 25.0, 30.0),
    )
    result = model.forecast_covariance(_signals(19.0, 26.0), [[4.0, 1.0], [1.0, 9.0]])
    np.testing.assert_allclose(result, [[16.0, 5.0], [5.0, 32.0]])


def test_forecast_covariance_scales_code_axes_and_leaves_phase_axis_unscaled():
    model = GNSSSignalQualityModel(
        baseline_multiplier=4.0,
        shared_variance_m2=1.0,
        band_variances_m2=(0.0, 0.0, 0.0, 0.0),
    )
    result = model.forecast_covariance(
        _signals(32.0, 32.0),
        [[4.0, 0.5], [0.5, 9.0]],
        kinds=("code", "phase"),
    )
    np.testing.assert_allclose(result, [[17.0, 1.0], [1.0, 9.0]])


def test_quality_mapping_rejects_unknown_fields_and_negative_quality():
    with pytest.raises(ValueError, match="unknown"):
        GNSSSignalQualityModel.from_mapping({"unexpected": 1})
    with pytest.raises(ValueError, match="nonnegative"):
        GNSSSignalQualityModel().quality_dbhz({"signal_quality_dbhz": -1.0})
    with pytest.raises(ValueError, match="both"):
        GNSSSignalQualityModel.from_mapping({"band_variances_m2": [1, 1, 1, 1], "signal_variances_m2": [1, 1, 1, 1]})


def test_acquisition_quality_model_changes_filter_weighting_without_changing_default():
    rows, product, _, truth = _FIXTURE["fixture"](("G",))
    baseline = acquire(rows[0], product, systems=("G",))
    for signal in rows[0]["signals"]:
        signal.setdefault("native", {})["S2W"] = {"value": 32.0}
    model = GNSSSignalQualityModel(
        baseline_multiplier=0.5,
        shared_variance_m2=4.0,
        band_variances_m2=(1.0, 1.0, 1.0, 1.0),
    )
    weighted = acquire(rows[0], product, systems=("G",), signal_quality_model=model)
    assert weighted["used"] == baseline["used"]
    assert not np.allclose(weighted["covariance"], baseline["covariance"])
    np.testing.assert_allclose(weighted["position_m"], baseline["position_m"], atol=1e-3)
    assert np.allclose(truth[0, :3] * 1000.0, baseline["position_m"], atol=0.005)


def test_recover_records_opt_in_quality_model_and_preserves_default():
    rows, product, orbit, _ = _FIXTURE["fixture"](("G",))
    quality_rows = copy.deepcopy(rows)
    for row in quality_rows:
        for signal in row["signals"]:
            signal.setdefault("native", {})["S2W"] = {"value": 32.0}
    model = GNSSSignalQualityModel(
        baseline_multiplier=0.5,
        shared_variance_m2=4.0,
        band_variances_m2=(1.0, 1.0, 1.0, 1.0),
    )
    default = recover(rows, product, orbit, _FIXTURE["rotation"], fit_count=13, mode="code")
    weighted = recover(
        quality_rows,
        product,
        orbit,
        _FIXTURE["rotation"],
        fit_count=13,
        mode="code",
        signal_quality_model=model,
    )
    assert "signal_quality_model" not in default
    assert weighted["signal_quality_model"] == model.to_mapping()
    assert weighted["batch"]["covariance"] != default["batch"]["covariance"]
    assert weighted["holdout"][-1]["innovation_covariance"] != default["holdout"][-1]["innovation_covariance"]

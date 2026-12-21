"""Verification for the native ground-observable comparison fixture."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/comparison_orbit.py"))
generate = EXAMPLE["generate"]


def _group(rows, measurement_id, component):
    return next(row for row in rows if row["measurement_id"] == measurement_id and row["component"] == component)


def test_generation_is_native_and_json_safe():
    rows = generate(draws=3)
    assert len(rows) == 8 * 3
    row = _group(rows, "ground-0360", "range_km")
    assert row["profile"] == "ground"
    assert row["frame"] == "EME2000" and row["time_system"] == "UTC"
    assert row["units"] == "km" and row["sigma"] == pytest.approx(0.01)
    assert len(row["baseline"]) == len(row["alternate"]) == 3
    assert len(row["offsets"]) == 3 and len(row["offsets"][0]) == 6
    assert all(packet["schema"] == "oel.measurement_prediction.v1" for packet in row["baseline"])
    assert all(packet["summary"]["predicted"] == 8 for packet in row["alternate"])
    assert all(packet_row["available_s"] == 0.0 for packet_row in row["baseline"][0]["rows"])
    assert all(
        _group(rows, packet_row["measurement_id"], "elevation_deg")["observed"] >= 0.0
        for packet_row in row["baseline"][0]["rows"]
    )
    json.dumps(rows, allow_nan=False)


def test_shared_initial_draws_are_reproducible_and_paired():
    first = generate(draws=2, seed=7)
    second = generate(draws=2, seed=7)
    third = generate(draws=2, seed=8)
    assert first == second
    row, other = _group(first, "ground-0360", "elevation_deg"), _group(third, "ground-0360", "elevation_deg")
    assert row["baseline"][0]["sha256"] != other["baseline"][0]["sha256"]
    # The paired candidates share the same sampled initial state.  Their
    # trajectory digests differ only because their declared dynamics differ.
    base_prov = row["baseline"][0]["rows"][-1]["provenance"]
    alt_prov = row["alternate"][0]["rows"][-1]["provenance"]
    assert base_prov["trajectory_sha256"] != alt_prov["trajectory_sha256"]


def test_truth_switch_changes_late_observations_and_model_controls():
    baseline = generate(draws=1, truth="baseline")
    alternate = generate(draws=1, truth="alternate")
    early_base = _group(baseline, "ground-0180", "range_km")["observed"]
    early_alt = _group(alternate, "ground-0180", "range_km")["observed"]
    late_base = _group(baseline, "ground-0420", "range_km")["observed"]
    late_alt = _group(alternate, "ground-0420", "range_km")["observed"]
    assert early_base == pytest.approx(early_alt, abs=1e-9)
    assert abs(late_base - late_alt) > 0.01
    assert all(row["truth"] == "alternate" for row in alternate)


def test_sigma_and_step_controls_are_explicit():
    precise = generate(draws=1, sigma_scale=1.0)
    broad = generate(draws=1, sigma_scale=10.0)
    assert _group(broad, "ground-0360", "range_km")["sigma"] == pytest.approx(0.1)
    assert _group(precise, "ground-0360", "range_km")["observed"] == pytest.approx(
        _group(broad, "ground-0360", "range_km")["observed"], abs=1e-12
    )
    coarse = generate(draws=1, step_s=20.0)
    fine = generate(draws=1, step_s=10.0)
    values = [
        _group(coarse, "ground-0420", component)["baseline"][0]["rows"][-1]["predicted"][index]
        for index, component in enumerate(("azimuth_deg", "elevation_deg", "range_km"))
    ]
    fine_values = [
        _group(fine, "ground-0420", component)["baseline"][0]["rows"][-1]["predicted"][index]
        for index, component in enumerate(("azimuth_deg", "elevation_deg", "range_km"))
    ]
    assert np.linalg.norm(np.asarray(values) - np.asarray(fine_values)) < 0.1


@pytest.mark.parametrize("bad", [dict(draws=0), dict(draws=65), dict(truth="unknown"), dict(sigma_scale=0)])
def test_invalid_controls_fail_closed(bad):
    with pytest.raises(ValueError):
        generate(**bad)

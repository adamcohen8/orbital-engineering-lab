from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sim.pro_slr_od.precision_fit import (
    SCHEMA,
    PrecisionSlrFitOptions,
    _component_covariance,
    prepare_precision_geodesy_rows,
    prepare_precision_rows,
    read_precision_fit,
    write_precision_fit,
)


def test_precision_options_are_explicit_and_bounded():
    options = PrecisionSlrFitOptions(degree=20, order=20, step_s=15, apply_pole_tide=True)
    assert options.identity()["schema"] == SCHEMA
    with pytest.raises(ValueError, match="degree"):
        PrecisionSlrFitOptions(degree=21)
    with pytest.raises(ValueError, match="station_tide_system"):
        PrecisionSlrFitOptions(station_tide_system="implicit")
    with pytest.raises(ValueError, match="positive"):
        PrecisionSlrFitOptions(process_scale=0)


def test_prepare_rows_binds_physical_policy_without_inventing_offsets(monkeypatch, tmp_path):
    import sim.pro_slr_od.precision_fit as owner

    eop = tmp_path / "eop.txt"
    eop.write_text("eop fixture\n")
    row = {
        "measurement_id": "crd:0000:0000",
        "station_id": "ABCD",
        "time_jd_utc": 2460000.5,
        "correction_flags": {"tropospheric_refraction_applied": False, "center_of_mass_applied": False},
        "target_metadata": {"ilrs_id": "7603901"},
    }
    monkeypatch.setattr(owner.pooled, "_observations", lambda problem: ([dict(row)], []))
    monkeypatch.setattr(owner, "apply_solid_earth_station_tides", lambda rows, **_: [dict(rows[0])])
    monkeypatch.setattr(owner, "apply_station_pole_tides", lambda rows, **_: [dict(rows[0])])
    problem = SimpleNamespace(object_id="LAGEOS-1", crd_sha256="a" * 64)
    rows, identity = prepare_precision_rows(
        problem,
        eop_path=eop,
        options=PrecisionSlrFitOptions(apply_pole_tide=True),
        center_of_mass_offsets_km={"ABCD": -2.5e-7},
    )
    assert rows[0]["corrections"]["center_of_mass"]["one_way_equivalent_km"] == -2.5e-7
    assert rows[0]["corrections"]["station_eccentricity"] == {"status": "unmodeled"}
    assert rows[0]["precision_fit_policy"]["station_tides"]
    assert rows[0]["precision_fit_policy"]["pole_tide"]
    assert identity["crd_sha256"] == "a" * 64
    assert identity["earth_orientation_sha256"]


def test_pole_tide_preserves_station_eccentricity_and_its_source(monkeypatch, tmp_path):
    import sim.dynamics.orbit.frames as frames
    import sim.pro_slr_od.precision_fit as owner

    eop = tmp_path / "eop.txt"
    eop.write_text("eop fixture\n")
    monkeypatch.setattr(frames, "_interp_eop", lambda *_: (0.3, 0.2, 0.0, 37.0))
    tie = {"status": "model", "ecef_offset_km": [0.001, 0.0, 0.0], "source_sha256": "b" * 64}
    row = {
        "station_id": "ABCD",
        "station_metadata": {"ecef_km": [4500.0, 0.0, 4500.0]},
        "time_jd_utc": 2460000.5,
        "correction_flags": {},
        "corrections": {"station_eccentricity": dict(tie)},
    }
    monkeypatch.setattr(owner.pooled, "_observations", lambda problem: ([row], []))
    rows, _ = prepare_precision_rows(
        SimpleNamespace(object_id="LAGEOS-1", crd_sha256="a" * 64),
        eop_path=eop,
        options=PrecisionSlrFitOptions(apply_station_tides=False, apply_pole_tide=True),
    )
    assert rows[0]["station_metadata"]["ecef_km"] != row["station_metadata"]["ecef_km"]
    assert rows[0]["corrections"]["station_eccentricity"] == tie


def test_precision_geodesy_setup_binds_crd_and_asset_receipts(monkeypatch, tmp_path):
    import sim.pro_slr_od.precision_fit as owner

    coordinates = tmp_path / "coordinates.ssc"
    coordinates.write_text("ITRF fixture\n")
    eop = tmp_path / "eop.txt"
    eop.write_text("EOP fixture\n")
    source = "a" * 64
    row = {
        "measurement_id": "crd:0000:0000",
        "source_sha256": source,
        "station_id": "ABCD",
        "time_jd_utc": 2460000.5,
        "station_metadata": {"ecef_km": [1.0, 2.0, 3.0]},
        "target_metadata": {"ilrs_id": "7603901"},
        "bin_rms_ps": 1.0,
        "raw_range_count": 1,
    }
    packet = {
        "source_sha256": source,
        "sessions": [
            {
                "station": {"code": "ABCD", "pad_id": "0001"},
                "target": {"ilrs_id": "7603901"},
                "start_jd_utc": 2460000.4,
                "end_jd_utc": 2460000.6,
                "normal_points": [{"time_jd_utc": 2460000.5}],
            }
        ],
    }
    monkeypatch.setattr(owner, "validate_crd_station_identities", lambda *_args: None)
    monkeypatch.setattr(
        owner,
        "apply_itrf2020_station_positions",
        lambda rows, *_args, **_kwargs: [dict(rows[0], itrf2020_applied=True)],
    )
    result, identity = prepare_precision_geodesy_rows(
        [row],
        packet=packet,
        station_catalog={"ABCD": {"cdp_pad_id": "0001", "domes_id": "D", "itrf_source_url": "https://example.org"}},
        station_coordinates_path=coordinates,
        eop_path=eop,
        apply_station_tides=False,
        apply_srp_tie=False,
    )
    assert result[0]["itrf2020_applied"]
    assert "slr_noise_session_reference" in result[0]
    assert identity["station_coordinates_sha256"]
    assert identity["itrf"]["srp_tie"] is False


def test_component_covariance_retains_full_cross_time_terms():
    components = np.zeros((5, 3, 3))
    components[0] = np.array([[2.0, 0.2, 0.0], [0.2, 2.0, 0.4], [0.0, 0.4, 1.0]])
    components[1] = np.eye(3) * 0.5
    components[2] = np.ones((3, 3)) * 0.1
    components[3] = np.eye(3) * 0.2
    components[4] = np.ones((3, 3)) * 0.05

    class Noise:
        @staticmethod
        def covariance_km2(rows):
            return np.eye(len(rows)) * 0.3

    covariance = _component_covariance(
        SimpleNamespace(),
        [{"measurement_id": str(i)} for i in range(3)],
        components,
        Noise(),
        PrecisionSlrFitOptions(),
    )
    assert covariance[0, 1] > 0.0
    np.linalg.cholesky(covariance)


def test_precision_fit_receipt_round_trip_and_tamper_detection(tmp_path):
    result = {"schema": SCHEMA, "object_id": "LAGEOS-2", "score": {"rms_m": 0.03}}
    path = write_precision_fit(result, tmp_path / "fit")
    assert read_precision_fit(path) == result
    raw = json.loads(path.read_text())
    raw["score"]["rms_m"] = 3.0
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="digest"):
        read_precision_fit(path)

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging import api
from sim.imaging.source import ImagingSource
from sim.utils.geodesy import geodetic_to_ecef_km


def _source() -> ImagingSource:
    positions = np.asarray(
        [geodetic_to_ecef_km(0.0, 0.0, 500.0), geodetic_to_ecef_km(0.0, 0.0, 500.0)],
        dtype=float,
    )
    history = AnalysisHistory(
        object_id="satellite", product_kind="test", state_provider_id="fixture", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.asarray((0.0, 10.0)),
        position_eci_km=positions, velocity_eci_km_s=np.zeros_like(positions),
    )
    return ImagingSource(
        history, FrameContext(),
        {
            "run_id": "run", "source_sha256": "a" * 64, "config_sha256": "b" * 64,
            "object_id": "satellite", "initial_jd_utc": 2451545.0,
            "state_provider_id": "fixture", "attitude_source_kind": "not_required",
        },
    )


def _request() -> dict:
    return {
        "analysis_id": "api-discovery",
        "object_id": "satellite",
        "payload_id": "sar",
        "view_kind": "simulated_acquisitions",
        "payload": {
            "mode": "stripmap", "wavelength_m": 0.03, "range_bandwidth_hz": 1.0e8,
            "maximum_off_nadir_rad": math.radians(30.0),
        },
        "pointing": {"mode": "nadir"},
        "acquisitions": [
            {
                "acquisition_id": "pass-a", "start_s": 0.0, "end_s": 10.0,
                # A partial override must inherit the complete global payload.
                "payload": {"maximum_off_nadir_rad": math.radians(30.0)},
            },
            {
                "acquisition_id": "pass-b", "start_s": 0.0, "end_s": 10.0,
                "payload": {"maximum_off_nadir_rad": math.radians(5.0)},
            },
        ],
        "points": [
            {"latitude_deg": 0.0, "longitude_deg": 0.0},
            {"latitude_deg": 0.0, "longitude_deg": 30.0},
            {"latitude_deg": 0.0, "longitude_deg": 0.0, "altitude_km": 1.0},
        ],
        "scene": {"kind": "uniform", "sigma0_db": -10.0, "clutter_sigma0_db": -20.0},
    }


def _observation_keys(product_dir):
    with sqlite3.connect(Path(product_dir) / "imaging_review.sqlite") as connection:
        return [
            tuple(row)
            for row in connection.execute(
                "SELECT acquisition_id, point_lat_deg, point_lon_deg, point_height_km, disposition, reason_code "
                "FROM imaging_point_observations ORDER BY point_lat_deg, point_lon_deg, point_height_km, acquisition_id"
            )
        ]


def test_api_discovery_filter_preserves_exhaustive_evaluator_parity_and_scene_evidence(tmp_path, monkeypatch) -> None:
    request = _request()
    bounded = api._derive(_source(), ".", request, tmp_path / "bounded")

    import sim.imaging.discovery as discovery

    def world_fallback(*_args, **_kwargs):
        raise RuntimeError("test exhaustive fallback")

    monkeypatch.setattr(discovery, "collection_index", world_fallback)
    exhaustive = api._derive(_source(), ".", request, tmp_path / "exhaustive")

    bounded_rows = _observation_keys(bounded["product_dir"])
    exhaustive_rows = _observation_keys(exhaustive["product_dir"])
    assert {row[:4] for row in bounded_rows} <= {row[:4] for row in exhaustive_rows}
    from sim.imaging.query import best_point_resolution

    bounded_answer = best_point_resolution(
        bounded["product_dir"], {"latitude_deg": 0.0, "longitude_deg": 30.0}
    )
    exhaustive_answer = best_point_resolution(
        exhaustive["product_dir"], {"latitude_deg": 0.0, "longitude_deg": 30.0}
    )
    assert bounded_answer["winner"] is None
    assert exhaustive_answer["winner"] is None
    assert bounded_answer["status"] in {"no_qualifying_observation", "unavailable"}
    assert exhaustive_answer["status"] in {"no_qualifying_observation", "unavailable"}
    metadata = bounded["manifest"]["metadata"]["discovery"]
    assert metadata["filtered_acquisitions"] > 0
    assert metadata["elevation_world_fallback_points"] == 1
    assert metadata["request_failure_world_fallback"] is None
    with sqlite3.connect(bounded["product_dir"] + "/imaging_review.sqlite") as connection:
        row = connection.execute(
            "SELECT provenance_json FROM imaging_point_observations WHERE point_height_km = 0.0 LIMIT 1"
        ).fetchone()
    provenance = json.loads(row[0])
    assert provenance["scene_sampling"]["available"] is True
    assert provenance["scene_sampling"]["sigma0_db"] == -10.0
    assert provenance["scene_sampling"]["clutter_sigma0_db"] == -20.0
    assert provenance["scene_sampling"]["provenance"]["radiometry_interpolation"] == "uniform_input_db10_no_interpolation"

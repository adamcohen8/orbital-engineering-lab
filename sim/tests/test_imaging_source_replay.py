"""Verify that a scenario output and a post-run literal query use the same evidence."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

from sim.imaging.api import derive_imaging, evaluate_imaging_point, query_imaging
from sim.imaging.store import ImagingReviewStore

ROOT = Path(__file__).resolve().parents[2]


def test_scenario_and_postprocess_observe_the_same_literal_exposure():
    # Near the initial equatorial subtrack at 2461041.5 JD UTC. Both points
    # lie close to the track on a global map, but only one is in the camera.
    scene = yaml.safe_load((ROOT / "examples/imaging/coastal_three_mode.yaml").read_text())
    # Pin the reference frame, state, and epoch independently of demo revisions.
    scene["simulator"].update(duration_s=8.0, dt_s=2.0, initial_jd_utc=2461041.5)
    state = scene["objects"]["coastal_imager"]["initial_state"]
    state.update(position_eci_km=[6878.137, 0.0, 0.0], velocity_eci_km_s=[0., 7.612608, 0.])
    request = {
        "analysis_id": "equatorial_frame", "object_id": "coastal_imager", "payload_id": "camera",
        "pointing": {"mode": "nadir"},
        "payload": {"sensor_id": "camera", "mode": "framing", "wavelength_nm": 550., "aperture_m": 0.20,
                    "focal_length_m": 0.50, "detector_pitch_um": 5., "nominal_exposure_s": 0.1,
                    "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.05}},
        "acquisitions": [{"acquisition_id": "frame", "start_s": 1., "end_s": 6.,
                          "exposure_start_s": 3.0}],
        "points": [{"latitude_deg": 0., "longitude_deg": -100.5},
                   {"latitude_deg": 0., "longitude_deg": -98.0}],
    }
    output_root = ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_root, prefix=".imaging-source-") as path:
        workspace = Path(path)
        run = workspace / "trajectory"
        scene["outputs"]["output_dir"] = str(run)
        scene["outputs"]["orbital_analysis"] = {
            "enabled": True, "imaging": [{"analysis_id": request["analysis_id"],
                                         "source_object_id": request["object_id"],
                                         "request": request}],
        }
        config = workspace / "scenario.yaml"
        config.write_text(yaml.safe_dump(scene, sort_keys=False))
        for args in (["--validate-only"], []):
            process = subprocess.run(
                [sys.executable, "run_simulation.py", "--config", str(config), *args],
                cwd=ROOT, capture_output=True, text=True,
            )
            assert process.returncode == 0, (process.stdout, process.stderr)
        (manifest,) = run.rglob("imaging_manifest.json")
        db = run / "review/run.sqlite"
        source_digest = hashlib.sha256(db.read_bytes()).hexdigest()
        standalone = derive_imaging(run, request, output_dir=workspace / "post")
        assert standalone["manifest"]["source_database_sha256"] == source_digest
        # Byte content may include publication metadata. Scientific identity,
        # the winning observation and the dimensional outputs must all match.
        point = {"latitude_deg": 0., "longitude_deg": -100.5}
        winner = query_imaging(manifest.parent, point)["winner"]
        if winner is None:
            with ImagingReviewStore(manifest.parent) as store:
                pytest.fail(str(store.query(
                    "SELECT point_lon_deg, disposition, reason_code, start_s, end_s, quality_json "
                    "FROM imaging_point_observations"
                )))
        assert winner["observation_id"] == query_imaging(standalone["product_dir"], point)["winner"]["observation_id"]
        assert winner["start_s"] == 3.0
        assert winner["end_s"] == pytest.approx(3.1)
        assert winner["resolution_axis_1_m"] > 0 and winner["resolution_axis_2_m"] > 0
        assert query_imaging(manifest.parent, {**point, "longitude_deg": -98.0})["winner"] is None
        literal = evaluate_imaging_point(
            run, manifest.parent, 0., -100.5, selection={"time_selector": "at_time", "time_s": 3.05},
        )
        assert literal["answer"]["winner"]["observation_id"] == winner["observation_id"]
        uncached = evaluate_imaging_point(
            run, manifest.parent, 0., -100.501, selection={"time_selector": "at_time", "time_s": 3.05},
            output_dir=workspace / "nearby",
        )
        assert uncached["answer"]["winner"]["point_lon_deg"] == pytest.approx(-100.501)
        assert uncached["answer"]["winner"]["observation_id"] != winner["observation_id"]
        assert query_imaging(literal["product_dir"], {**point, "time_selector": "at_time", "time_s": 3.1})["winner"] is None
        with ImagingReviewStore(literal["product_dir"]) as store:
            (row,) = store.query("SELECT observation_id, quality_json FROM imaging_point_observations WHERE observation_id=?",
                                 (winner["observation_id"],))
            assert json.loads(row["quality_json"])["quality_time_s"] == pytest.approx(3.05)
        assert hashlib.sha256(db.read_bytes()).hexdigest() == source_digest

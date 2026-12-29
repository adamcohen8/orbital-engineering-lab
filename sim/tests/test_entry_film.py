"""The evidence clock must never show thrust before ignition."""

import numpy as np
import pytest

from sim.review.entry_film import _interpolator, _load_product, _time_map


def test_burn_edges_and_antipodal_quaternions():
    times = [0.0, 100.0, 100.5, 5000.0]
    product = {
        "samples": [
            dict(
                time_s=t,
                phase="trim" if i == 1 else "coast",
                force_eci_n=[float(i == 1), 0, 0],
                attitude_quat_bn=[(-1) ** i, 0, 0, 0],
            )
            for i, t in enumerate(times)
        ]
    }
    clock, _, sample = _interpolator(product)
    physical, video = _time_map(clock, product, 60.0)
    assert list(physical) == times
    assert np.all(np.diff(video) > 0)
    for t in (99.99, 100.0, 100.49, 100.5, 5000.0):
        frame = sample(t)
        assert bool(frame["force_eci_n"][0]) == (100.0 <= t < 100.5)
        assert (frame["phase"] == "trim") == (100.0 <= t < 100.5)
        assert np.linalg.norm(frame["attitude_quat_bn"]) == pytest.approx(1)


def test_reject_incomplete_or_unordered_telemetry():
    with pytest.raises(ValueError, match="strictly increasing"):
        _load_product({"samples": [{"time_s": 1}, {"time_s": 1}]})
    with pytest.raises(ValueError, match="thermal history"):
        _load_product({"samples": [{"time_s": 0}, {"time_s": 1}]})


def test_portable_mesh_requires_bounded_mp4_and_full_telemetry(tmp_path):
    import json

    from sim.review.animation_planning import (
        ReviewAnimationSpec,
        plan_portable_atmospheric_pass,
        render_portable_atmospheric_pass,
    )

    path = tmp_path / "product.json"
    row = dict(
        position_eci_km=[6878.0, 0, 0],
        velocity_eci_km_s=[0, 7.6, 0],
        attitude_quat_bn=[1.0, 0, 0, 0],
        mass_kg=220.0,
        altitude_km=500.0,
        inclination_deg=0.0,
        eccentricity=0.001,
        heat_rate_w_m2=0.0,
        pressure_pa=0.0,
        load_g=0.0,
        delta_v_m_s=0.0,
        alpha_deg=0.0,
        beta_deg=0.0,
        bank_deg=0.0,
        temperatures_k={"nose": 300.0},
        phase="coast",
        lift_eci_n=[0, 0, 0],
        drag_eci_n=[0, 0, 0],
        force_eci_n=[0, 0, 0],
    )
    path.write_text(
        json.dumps({"schema_version": "oel.atmospheric_pass.v1", "samples": [dict(row, time_s=i) for i in range(3)]})
    )
    opts = dict(recipe_id="atmospheric_pass_3d", artifact_id="movie", extra={"renderer": "entry_film_3d"})
    with pytest.raises(ValueError, match="MP4"):
        plan_portable_atmospheric_pass(path, ReviewAnimationSpec(**opts, file_format="gif", fps=5))
    spec = ReviewAnimationSpec(**opts, fps=24)
    plan = plan_portable_atmospheric_pass(path, spec)
    assert plan["render_frame_count"] == 1440 and plan["recipe"]["renderer_id"] == "entry_film_3d"
    assert plan["time_map_physical_s"] == [0, 2]
    from dataclasses import replace

    from sim.review.animation_planning import plan_review_animation, render_review_animation

    general = replace(spec, extra={**spec.extra, "evidence_path": str(path)})
    general_plan = plan_review_animation(tmp_path, general)
    assert general_plan["recipe"]["renderer_id"] == "entry_film_3d"
    with pytest.raises(ValueError, match="render_portable_atmospheric_pass"):
        render_review_animation(
            tmp_path, general, animation_plan_id=general_plan["animation_plan_id"],
            path=tmp_path / "wrong-renderer.mp4", record=False,
        )

    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="stale"):
        render_portable_atmospheric_pass(
            path, spec, animation_plan_id=plan["animation_plan_id"], path=tmp_path / "movie.mp4"
        )


@pytest.mark.parametrize("altitude", [94.7, 500.0])
def test_earth_limb_matches_tangent_and_nadir_range(altitude):
    from sim.review.entry_earth import EARTH_RADIUS_KM, _intersection

    distance = EARTH_RADIUS_KM + altitude
    dip = np.arccos(EARTH_RADIUS_KM / distance)
    # Test unnormalized camera rays immediately above and below the limb.
    angles = np.array([dip - 0.001, dip, dip + 0.001, np.pi / 2])
    length, clearance = _intersection(distance, 2 * np.sin(angles), 4)
    assert clearance[0] > 0 > clearance[2]
    assert clearance[1] == pytest.approx(0, abs=1e-8)
    assert length[1] * 2 == pytest.approx(np.sqrt(distance**2 - EARTH_RADIUS_KM**2))
    assert length[-1] * 2 == pytest.approx(altitude)


def test_orbital_horizon_spans_scene_and_flattens_during_descent():
    from sim.review.entry_earth import OPTICAL_CENTER, _camera_grid, _intersection

    x, y, norm2, _ = _camera_grid((916, 720))
    horizons = []
    for altitude in (500, 95):
        pitch = np.radians(21 + 3.8 * altitude / 500)
        inward = np.sin(pitch) - y * np.cos(pitch)
        _, clearance = _intersection(6378.137 + altitude, inward, norm2)
        assert (clearance[0] > 0).all()
        assert (clearance[-1] < 0).all()
        row = np.argmax(clearance <= 0, axis=0)
        mid = int(OPTICAL_CENTER[0] // 2)
        horizons.append((row[mid], row[0] - row[mid]))
        assert row.size == x.size
    assert horizons[1][0] < horizons[0][0]
    assert 0 < horizons[1][1] < horizons[0][1]

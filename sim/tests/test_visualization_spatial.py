"""Independent spatial projection and evidence controls."""

import json

import numpy as np
import pytest

from sim.review.spatial_evidence import OFFSET, XYZ, spatial_packet
from sim.review.visual_rendering import render, verify_bundle
from sim.review.visualization import inspect_source, plan, verify_plan

FRAME = dict(
    axes="body_fixed", origin="Hub", epoch="test origin", time_scale="test seconds", orientation="right-handed lab axes"
)


def source(points, frame=FRAME, **extra):
    rows = [dict(time_s=i, position_km=p, object_id="tip", segment="first", **extra) for i, p in enumerate(points)]
    return spatial_packet(frame=frame, role="geometry", provenance="analytic test", rows=rows)


def view(packet, **camera):
    spec = inspect_source(packet)["spatial_examples"][0]
    panel = spec["panels"][0]
    if camera:
        panel.pop("plane")
        panel.update(
            type="spatial_3d",
            camera=dict({"projection": "orthographic", "azimuth_deg": 0, "elevation_deg": 0}, **camera),
        )
    return spec


def layer(spec):
    return spec["panels"][0]["layers"][0]


def compile_view(spec, packet):
    return plan(spec, {"arc": packet})["data"]["panels"]["scene"][0]


def test_same_samples_independent_planes_cam_and_pixels(tmp_path):
    from sim.plotting.scientific_view import scientific_figure

    packet = source([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3]])
    spec = view(packet)
    spec.update(outputs=["png", "svg"], layout={"columns": 2}, title="Coordinate control")
    spec["panels"].append(dict(view(packet, focus_km=[0, 0, 0])["panels"][0], id="oblique"))
    sources = {"arc": packet}
    p = plan(spec, sources)
    with scientific_figure(p) as (fig, _, report):
        assert report.automated_status == "passed"
        for ax, expected in zip(
            fig.axes, [[[1, 0], [0, 1], [0, 0], [1, 2]], [[0, 0], [1, 0], [0, 1], [2, 3]]], strict=True
        ):
            np.testing.assert_allclose(ax.lines[0].get_xydata(), expected, atol=1e-14)
            a, b, c = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
            assert np.linalg.norm(a - b) == pytest.approx(np.linalg.norm(a - c))
    receipt = render(p, sources, output=tmp_path / "pair", expected_sha256=p["sha256"])
    verify_bundle(tmp_path / "pair", sources, expected_receipt_sha256=receipt["receipt_sha256"])
    assert set(receipt["quality"]) == {"png", "svg"}
    p["data"]["cameras"]["oblique"]["eye_km"][0] += 1
    with pytest.raises(ValueError, match="digest"):
        verify_plan(p, sources, expected_sha256=p["sha256"])


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_batch_camera_preserves_scalar_projection_bytes(monkeypatch, projection):
    from copy import deepcopy

    from sim.review import spatial_camera as camera

    rng = np.random.default_rng(712)
    xyz = rng.normal(size=(257, 3))
    xyz[0] = [-0., 0., -0.]
    rows = [[i * 2, *p] for i, p in enumerate(xyz.tolist())]
    item = dict(rows=rows, frame=FRAME, objects=["tip"] * len(rows))
    series = [
        dict(item, segments=[[r[0] for r in rows]]),
        dict(item, endpoints=(xyz + 0.01).tolist()),
        dict(item, segments=[[r[0] for r in rows]], color=["a"] * 128 + ["b"] * 129),
    ]
    panel = dict(
        type="spatial_3d", aspect="equal", frame=FRAME["axes"],
        camera=dict(
            projection=projection, azimuth_deg=-43, elevation_deg=17, roll_deg=38,
            focus_km=[0.1, -0.5, 0.2], distance_km=64, fov_deg=50,
        ),
    )
    scalar = deepcopy(series)
    state = camera.project(panel, series)
    assert series[0]["drawn_paths"] == [list(range(0, 514, 2))]
    assert series[2]["drawn_paths"] == [list(range(0, 256, 2)), list(range(256, 514, 2))]
    with np.errstate(under="ignore"):
        assert camera._visible_batch(state, rows, {}) is not None
    monkeypatch.setattr(camera, "_visible_batch", lambda *args: None)
    reference = camera.project(panel, scalar)
    assert json.dumps([state, series]) == json.dumps([reference, scalar])


def test_batch_camera_retains_missing_clipped_and_occluded_samples():
    from sim.review import spatial_camera as camera

    rows = [[i, 0., 0., 0.] for i in range(32)]
    rows[2][1:] = [None] * 3
    rows[3][1] = 11.
    rows[4][2] = 12.
    rows[5][1] = -2.
    panel = dict(
        type="spatial_3d", aspect="equal", frame=FRAME["axes"],
        camera=dict(
            projection="perspective", azimuth_deg=0, elevation_deg=0,
            focus_km=[0, 0, 0], distance_km=10, fov_deg=60,
        ),
    )
    item = dict(rows=rows, frame=FRAME)
    camera.project(panel, [item])
    assert item["visibility"][2:6] == ["missing", "clipped", "clipped", "visible"]
    assert item["depth_km"][2:6] == [None, -1., 10., 12.]
    body = dict(rows=[[0, -1., 0., 0.]], frame=FRAME, display_radius_km=0.5)
    rows[2][1:] = [0., 0., 0.]
    camera.project(panel, [item])
    assert item["visibility"][3:5] == ["clipped", "clipped"]
    rows[3][1] = 0.
    camera.project(panel, [item])
    assert item["visibility"][4] == "clipped"
    rows[4][2] = 0.
    camera.project(panel, [item, body])
    assert item["visibility"][5] == "occluded"


def test_perspective_clip_and_tracked_focus():
    packet = source([[0, 0, 0], [5, 1, 2], [9.8, 0, 0], [-3, 0, 0], [5, 8, 0]])
    spec = view(
        packet,
        projection="perspective",
        track=dict(layer=0, object_id="tip", time_s=0),
        distance_km=10,
        near_km=1,
        far_km=12,
        fov_deg=90,
    )
    values = compile_view(spec, packet)
    assert values["projected"] == [[0, [0, 0]], [1, [2, 4]], [2, None], [3, None], [4, None]]
    assert values["visibility"] == ["visible"] * 2 + ["clipped"] * 3
    layer(spec)["window_s"] = [1, 3]
    with pytest.raises(ValueError, match="Track"):
        compile_view(spec, packet)


def test_off_axis_camera_and_roll_preserve_handedness_and_distance():
    packet = source([[1, 3, -2]])
    spec = view(packet, azimuth_deg=40, elevation_deg=25, roll_deg=70, focus_km=[0, 0, 0])
    data = plan(spec, dict(arc=packet))["data"]
    basis = np.array(data["cameras"]["scene"]["basis"])
    np.testing.assert_allclose(np.cross(*basis[:2]), basis[2])
    assert np.linalg.det(basis) == pytest.approx(1)
    vector = np.array([1, 3, -2])
    np.testing.assert_allclose(basis.T @ (basis @ vector), vector)
    assert np.linalg.norm(basis @ vector) == pytest.approx(np.sqrt(14))


def test_moving_origin_velocity_and_inverse():
    from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci

    chief = np.array([7000, 0, 0, 0, 7, 0.0])
    delta = np.array([1, 2, 3, 0.1, 0.2, 0.3])
    deputy = ric_rect_state_to_eci(delta, chief[:3], chief[3:], numeric_backend="python")
    np.testing.assert_allclose(deputy, [7001, 2, 3, 0.098, 7.201, 0.3])
    np.testing.assert_allclose(eci_relative_to_ric_rect(deputy, chief, numeric_backend="python"), delta)


def test_occlusion_and_vector_endpoints():
    packet = source([[0, 0, 0], [-3, 0, 0], [3, 0, 0], [0, 2, 1]], displacement_km=[0, 2, 0])
    spec = view(packet, focus_km=[0, 0, 0])
    layer(spec).update(mark="vector", components=OFFSET, scale=2, window_s=[1, 3])
    spec["panels"][0]["layers"].append(
        dict(source="arc", mark="body", label="Hub", xyz=XYZ, window_s=[0, 0], radius_km=0.5, exaggeration=2)
    )
    values = compile_view(spec, packet)
    assert values["visibility"] == ["occluded", "visible", "visible"]
    assert values["endpoints"][-1] == [0, 6, 1]
    assert values["tips"][-1] == [6, 1]
    zero = source([[0, 1, 2]], displacement_km=[0, 0, 0])
    spec = view(zero)
    layer(spec).update(mark="vector", components=OFFSET, scale=10)
    assert compile_view(spec, zero)["zero"] == [0]


def test_segments_do_not_bridge_maneuvers_nulls_or_gaps():
    rows = [
        dict(position_km=p, time_s=t, segment="A" if t < 2 else "B", object_id="tip")
        for t, p in enumerate([[0, 0, 0], [1, 1, 1], [1, 1, 2], None, [2, 2, 2], [2, 2, 3]])
    ]
    rows[-1]["time_s"] = 10
    packet = spatial_packet(frame=FRAME, rows=rows, role="reconstruction", provenance="separate solution")
    spec = view(packet)
    layer(spec)["max_gap_s"] = 2
    result = compile_view(spec, packet)
    assert result["segments"] == [[0, 1], [2], [4], [5]]
    assert result["missing"] == 1 and result["visibility"][3] == "missing"
    assert result["role"] == "reconstruction"


def test_covariance_axes_and_independent_contour():
    covariance = [[5, 4, 0], [4, 5, 0], [0, 0, 4]]
    packet = source([[2, -1, 0]], covariance_km2=covariance)
    spec = view(packet)
    layer(spec).update(mark="ellipsoid", radius=2, interpretation="position_covariance")
    item = compile_view(spec, packet)
    np.testing.assert_allclose(item["semiaxes_km"], [2, 4, 6])
    np.testing.assert_allclose(np.abs(item["principal_axes"][-1]), [2**-0.5, 2**-0.5, 0])
    x, y = (np.array(item["sections"][1]) - [2, -1]).T
    # Principal XY projection of the marginal. Check all projected contours stay inside.
    assert np.max((5 * x**2 - 8 * x * y + 5 * y**2) / 9) <= 4 + 1e-12
    axes = source([[0, 0, 0]], covariance_km2=np.diag([1, 4, 9]).tolist())
    spec["sources"]["arc"]["sha256"] = axes["sha256"]
    x, y = np.array(compile_view(spec, axes)["sections"][1]).T
    np.testing.assert_allclose(x * x + y * y / 4, 4)


@pytest.mark.parametrize(
    "cov",
    [
        [],
        [[1, 0], [0, 1]],
        [[1, 2, 0], [0, 1, 0], [0, 0, 1]],
        np.diag([1, -1, 4]).tolist(),
        np.diag([0, 1, 4]).tolist(),
    ],
)
def test_refuse_bad_or_degenerate_covariance(cov):
    with pytest.raises(ValueError, match="covariance"):
        packet = source([[0, 0, 0]], covariance_km2=cov)
        spec = view(packet)
        layer(spec).update(mark="ellipsoid", radius=1, interpretation="position_covariance")
        compile_view(spec, packet)


@pytest.mark.parametrize(
    "mark,extra",
    [
        ("mesh", dict(faces=[[0, 1, 2]])),
        ("surface", dict(faces=[[0, 1, 2]])),
        ("plane", dict(u_km=[2, 1, 0], v_km=[0, 1, 1], window_s=[0, 0])),
        ("volume", dict(size_km=[1, 2, 3], window_s=[0, 0])),
        ("body", dict(label="Hub", radius_km=1, window_s=[0, 0])),
        ("ellipsoid", dict(radius=1, interpretation="position_covariance", window_s=[0, 0])),
        ("vector", dict(components=OFFSET, scale=1)),
        ("point", {}),
    ],
)
def test_primitive_replay(mark, extra, tmp_path):
    packet = source([[0, 0, 0], [1, 2, 0], [3, 0, 1]], covariance_km2=np.eye(3).tolist(), displacement_km=[1, -2, 3])
    spec = view(packet, azimuth_deg=-50, elevation_deg=30)
    layer(spec).update(mark=mark, **extra)
    spec.update(style={"theme": "dark"}, outputs=["png", "svg"])
    p = plan(spec, dict(arc=packet))
    r = render(p, dict(arc=packet), expected_sha256=p["sha256"], output=tmp_path / "view")
    assert r["quality"]["png"]["automated_status"] == "passed"
    assert json.loads((tmp_path / "view/table.json").read_text())[0]["values"] == p["data"]["panels"]["scene"][0]


def test_no_implicit_frame_change_or_fake_positions():
    from sim.review.visual_science import sample_packet

    packet = source([[0, 0, 0]])
    spec = view(packet)
    spec["panels"][0]["frame"] = "eci"
    with pytest.raises(ValueError, match="frame"):
        compile_view(spec, packet)
    fake = sample_packet(
        {a: dict(unit="km", role="measurement", definition="range") for a in XYZ},
        [dict.fromkeys(XYZ, 1)],
        provenance="raw measurements",
    )
    spec["sources"]["arc"].update(table="samples", sha256=fake["sha256"])
    with pytest.raises(ValueError, match="Raw measurements"):
        compile_view(spec, fake)
    with pytest.raises(ValueError, match="reconstruction"):
        spatial_packet(role="measurement", frame=FRAME, provenance="range", rows=[])


def test_orbital_singularities_and_wrap():
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    rows = []
    for t, angle in enumerate([359, 1, 3]):
        r, v = coe_to_rv_eci(a_km=7000, ecc=0, inc_deg=0, raan_deg=0, argp_deg=0, true_anomaly_deg=angle)
        rows.append(dict(object_id="demo", time_s=t, segment="coast", position_km=r.tolist(), velocity_km_s=v.tolist()))
    packet = spatial_packet(
        frame=dict(FRAME, axes="eci", origin="Earth"), role="simulation", provenance="circular control", rows=rows
    )
    spec = view(packet)
    spec["sources"]["arc"]["table"] = "elements"
    item = dict(source="arc", mark="line", x="time_s", y="phase_deg", max_gap_s=1)
    spec["panels"] = [dict(id="scene", type="cartesian", layers=[item])]
    with pytest.raises(ValueError, match="wrap"):
        compile_view(spec, packet)
    item["wrap"] = dict(period=360, origin=0)
    data = plan(spec, dict(arc=packet))["data"]
    meta = data["bindings"]["arc"]["tables"]["elements"]
    assert meta["example"]["phase_basis"] == "true longitude"
    assert all(meta["available"][k] == 0 for k in ("true_anomaly_deg", "argp_deg", "raan_deg"))
    assert data["panels"]["scene"][0]["segments"] == [[0], [1, 2]]


def test_rotating_is_not_chief_ric():
    packet = source([[1, 2, 3]], frame=dict(FRAME, axes="earth_moon_rotating", origin="barycenter"))
    spec = view(packet)
    spec["title"] = "Probe forecast in rotating RIC"
    with pytest.raises(ValueError, match="Frame mismatch"):
        compile_view(spec, packet)
    spec.pop("title")
    spec["panels"][0]["x_label"] = "Distance"
    with pytest.raises(ValueError, match="Omit x_label"):
        compile_view(spec, packet)


def test_review_reference_and_event_discontinuity(tmp_path):
    import sqlite3
    from contextlib import closing

    folder = tmp_path / "review"
    folder.mkdir()
    with closing(sqlite3.connect(folder / "run.sqlite")) as db:
        db.executescript("""
        CREATE TABLE run_metadata(run_id,scenario_name,config_sha256,samples,duration_s,review_schema_version);
        INSERT INTO run_metadata VALUES ('test','synthetic','frozen',3,4,'0.17');
        CREATE TABLE time_samples(sample_index INTEGER,time_s REAL);
        INSERT INTO time_samples VALUES (0,0),(1,2),(2,4);
        CREATE TABLE events(time_s REAL);
        INSERT INTO events VALUES (1.5);
        CREATE TABLE relative_state(chief_id,deputy_id,time_s,r_radial_km,i_intrack_km,c_crosstrack_km);
        INSERT INTO relative_state VALUES ('A','d',0,1,2,3),('A','d',2,4,5,6),('A','d',4,7,8,9),('B','d',0,10,11,12);
        CREATE TABLE object_state_frame(object_id,state_frame);
        INSERT INTO object_state_frame VALUES ('d','cr3bp_rotating');
        CREATE TABLE object_propagation(object_id,propagator_family,propagator_name);
        INSERT INTO object_propagation VALUES ('d','CR3BP','earth_moon CR3BP');
        CREATE TABLE object_state(object_id,time_s,pos_x_eci_km,pos_y_eci_km,pos_z_eci_km);
        INSERT INTO object_state VALUES ('d',0,1,2,3),('d',2,4,5,6),('d',4,7,8,9);
        """)
    rotating, relative = inspect_source(tmp_path)["spatial_examples"]
    rotating["panels"][0]["plane"] = "yz"
    result = compile_view(rotating, tmp_path)
    assert result["projected"] == [[0, [2, 3]], [1, [5, 6]], [2, [8, 9]]]
    assert result["frame"]["axes"] == "cr3bp_rotating"
    rotating["panels"][0]["frame"] = "eci"
    with pytest.raises(ValueError, match="frame"):
        compile_view(rotating, tmp_path)
    layer(relative).update(max_gap_s=4)
    assert compile_view(relative, tmp_path)["segments"] == [[0], [1, 2]]
    layer(relative).pop("where")
    with pytest.raises(ValueError, match="Reference change"):
        compile_view(relative, tmp_path)
    layer(relative).update(where={"chief_id": "A"})
    relative["panels"][0]["layers"].append(dict(layer(relative), where={"chief_id": "B"}))
    with pytest.raises(ValueError, match="reference"):
        compile_view(relative, tmp_path)


@pytest.mark.parametrize(
    "option",
    [
        dict(near_km=0),
        dict(distance_km=-1),
        dict(fov_deg=179),
        dict(roll_deg=float("nan")),
        dict(elevation_deg=91),
        dict(focus_km=[0, 0]),
    ],
)
def test_bad_camera(option):
    packet = source([[0, 1, 2]])
    with pytest.raises(ValueError):
        compile_view(view(packet, **option), packet)


def test_issued_snapshot_camera_does_not_reveal_future():
    from sim.review.visual_snapshot import make_snapshot

    rows = [dict(candidate_id="A", family="synthetic", simulation_time=0, x_km=1, y_km=2, z_km=3, available_s=0)]
    config = dict(
        product="orbit_candidates",
        revision="one",
        frame={k: v for k, v in FRAME.items() if k != "orientation"},
        constants={"distance_km": 1},
        cutoff_s=0,
    )
    packet = make_snapshot(rows=rows, **config)
    spec = view(packet, track=dict(layer=0, object_id="A", time_s=0))
    expected = plan(spec, dict(arc=packet))
    later = make_snapshot(rows=[*rows, dict(rows[0], simulation_time=2, available_s=3, z_km=5)], **config)
    assert plan(spec, dict(arc=later)) == expected
    spec["panels"][0]["camera"]["track"]["time_s"] = 2
    with pytest.raises(ValueError, match="Track"):
        plan(spec, dict(arc=later))


def test_large_offset_arc_locks_scale_after_layout_and_save(tmp_path):
    from sim.plotting.scientific_view import scientific_figure
    from sim.plotting.style import save_oel_figure

    packet = source([[310000, 18250, 220], [322000, 28910, 390], [329000, 31000, 410]])
    spec = view(packet)
    spec.update(layout={"columns": 2}, title="Asymmetric coordinate spans")
    spec["panels"].append(dict(view(packet, azimuth_deg=-55, elevation_deg=30)["panels"][0], id="camera"))
    saved = plan(spec, dict(arc=packet))
    with scientific_figure(saved) as (fig, metadata, _):
        for fmt in ("png", "svg"):
            save_oel_figure(fig, tmp_path / ("view." + fmt), dpi=160, metadata=metadata)
            for ax in fig.axes:
                assert ax.get_adjustable() == "box"
                a, b, c = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
                assert np.linalg.norm(a - b) == pytest.approx(np.linalg.norm(a - c), rel=1e-9)


def test_camera_clipping_does_not_turn_a_vector_into_an_empty_plot():
    packet = source([[0, 0, 0]], displacement_km=[10, 0, 0])
    spec = view(packet, focus_km=[0, 0, 0], distance_km=5)
    layer(spec).update(mark="vector", components=OFFSET, scale=1)
    with pytest.raises(ValueError, match="tip clipped"):
        compile_view(spec, packet)


def test_orthographic_track_centres_a_selected_endpoint():
    from sim.plotting.scientific_view import scientific_figure

    packet = source([[0, 0, 0], [1, 3, 1], [2, 7, 4]])
    spec = view(packet, track=dict(layer=0, object_id="tip", time_s=2))
    saved = plan(spec, dict(arc=packet))
    with scientific_figure(saved) as (fig, _, _):
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.transData.transform([0, 0]), ax.transAxes.transform([0.5, 0.5]), atol=1e-8)


def test_sampled_span_is_distinct_from_endpoint_and_signed_change():
    packet = source([[1, 100, 3], [0, 210, 2], [2, 180, -1]], frame=dict(FRAME, axes="rotating", origin="barycenter"))
    spec = view(packet)
    summary = compile_view(spec, packet)["coordinate_summary"]
    assert summary["last_minus_first_km"] == dict(X=1, Y=80, Z=-4)
    assert summary["sampled_max_minus_min_km"] == dict(X=2, Y=110, Z=4)
    assert summary["source_indices"] == [0, 2]
    assert "unavailable" in summary["convention"]
    missing = source([[1, 2, 3], None, [2, 3, 4]])
    assert "coordinate_summary" not in compile_view(view(missing), missing)


def test_projected_paths_match_the_rendered_links():
    from sim.plotting.scientific_view import scientific_figure

    packet = source([[0, 0, 0], [0, 1, 2], [6, 1, 2], [0, 3, 4]])
    spec = view(packet, focus_km=[0, 0, 0], distance_km=5)
    item = compile_view(spec, packet)
    assert item["drawn_paths"] == [] and "no connecting lines" in item["drawing"]
    layer(spec)["max_gap_s"] = 1
    saved = plan(spec, dict(arc=packet))
    assert saved["data"]["panels"]["scene"][0]["drawn_paths"] == [[0, 1]]
    with scientific_figure(saved) as (fig, _, _):
        np.testing.assert_allclose(fig.axes[0].collections[0].get_segments(), [[[0, 0], [1, 2]]])

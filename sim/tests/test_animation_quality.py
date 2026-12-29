from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import animation
from PIL import ImageDraw

from integrations.oel_mcp import PublicOELMCPHandlers
from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from sim.plotting import ground_track_plots
from sim.plotting.animation_quality import (
    animation_time_decimal_places,
    fixed_time_text_width,
    format_animation_time,
    save_animation_with_quality,
    select_bounded_animation_frames,
    select_contact_sheet_frames,
)
from sim.plotting.ground_track_plots import animate_ground_track
from sim.plotting.style import artifact_metadata, oel_plot_context
from sim.plotting.trajectory_animations import animate_multi_ric_2d_projections
from sim.review import (
    ReviewAnimationSpec,
    animation_rendering,
    plan_portable_atmospheric_pass,
    plan_review_animation,
    render_review_animation,
)
from sim.review.evidence_capsule import create_evidence_capsule


def _write_review_store(root: Path, *, samples: int = 7) -> None:
    review_dir = root / "review"
    review_dir.mkdir(parents=True)
    with sqlite3.connect(review_dir / "run.sqlite") as conn:
        conn.execute("CREATE TABLE run_metadata (scenario_name TEXT)")
        conn.execute("INSERT INTO run_metadata VALUES ('animation_quality_fixture')")
        conn.execute(
            "CREATE TABLE relative_state ("
            "time_s REAL, deputy_id TEXT, chief_id TEXT, "
            "r_radial_km REAL, i_intrack_km REAL, c_crosstrack_km REAL)"
        )
        rows = []
        for index in range(samples):
            time_s = float(index)
            rows.append(
                (
                    time_s,
                    "chaser",
                    "target",
                    0.2 * np.cos(0.5 * time_s),
                    -1.0 + 0.3 * time_s,
                    0.1 * np.sin(0.5 * time_s),
                )
            )
        conn.executemany("INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?)", rows)


def test_animation_time_format_is_stable_and_suppresses_negative_zero() -> None:
    times = [0.0, 0.25, 1.0]
    decimals = animation_time_decimal_places(times)
    width = fixed_time_text_width(times, decimal_places=decimals)

    assert decimals == 2
    assert format_animation_time(-0.0001, decimal_places=decimals, width=width).strip() == "0.00"
    assert len({len(format_animation_time(value, decimal_places=decimals, width=width)) for value in times}) == 1


@pytest.mark.parametrize(
    "times",
    [[0.0001, 0.0002], [0.0123, 1.0123], [0.0, 1.0, 3.25], [1e-20, 2e-20]],
)
def test_animation_time_labels_round_trip(times: list[float]) -> None:
    decimals = animation_time_decimal_places(times)
    width = fixed_time_text_width(times, decimal_places=decimals)
    labels = [format_animation_time(time, decimal_places=decimals, width=width) for time in times]

    assert [float(label) for label in labels] == times
    assert all(len(label) == width for label in labels)


def test_contact_sheet_selection_is_bounded_and_keeps_semantic_frames() -> None:
    selected = select_contact_sheet_frames(101, key_frame_indices=(17, 83), maximum=9)

    assert selected[0] == 0
    assert selected[-1] == 100
    assert 17 in selected
    assert 83 in selected
    assert len(selected) == 9


def test_quality_save_writes_decodable_gif_receipt_and_contact_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sim.plotting import animation_quality

    scans = []
    original_scan = animation_quality._scan_animation_frames

    def track_scan(*args, **kwargs):
        result = original_scan(*args, **kwargs)
        scans.append(bool(result["failed_frames"]))
        return result

    monkeypatch.setattr(animation_quality, "_scan_animation_frames", track_scan)
    target = tmp_path / "quality.gif"
    times = np.arange(4, dtype=float)
    metadata = artifact_metadata(scenario_name="quality_save", artifact_id="quality")
    with oel_plot_context(style_name="oel_light", metadata=metadata):
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(0.0, 3.0)
        ax.set_title("Animation quality fixture")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Value")
        (line,) = ax.plot([], [], label="evidence")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout(rect=(0.02, 0.07, 0.78, 0.96))

        def update(index: int):
            line.set_data(times[: index + 1], times[: index + 1])
            return [line]

        movie = animation.FuncAnimation(fig, update, frames=4, interval=200, blit=False)
        report = save_animation_with_quality(
            movie,
            fig,
            target,
            update=update,
            frame_values=range(4),
            frame_times_s=times,
            fps=5,
            camera_policy="fixed",
            metadata=metadata,
            artifact_id="quality",
            style_name="oel_light",
            format_limits={(0, "x"): (0.0, 3.0), (0, "y"): (0.0, 3.0)},
        )
        plt.close(fig)

    assert report.automated_status == "passed"
    assert report.encoding.decode_ok is True
    assert report.encoding.frame_count == 4
    assert scans in ([False], [True, False])
    assert target.is_file()
    assert target.with_suffix(".contact-sheet.png").is_file()
    receipt = json.loads(target.with_suffix(".quality.json").read_text(encoding="utf-8"))
    assert receipt["visual_qa_status"] == "pending_agent_review"
    assert receipt["failed_checks"] == []


def test_gif_stream_preserves_repeated_frames_and_palette_changes(tmp_path: Path) -> None:
    from PIL import Image

    from sim.plotting.animation_quality import _encode_animation

    target = tmp_path / "repeat.gif"
    colors = ["red", "red", "blue", "green"]
    fig = plt.figure(figsize=(1, 1), dpi=80)
    tile = plt.Rectangle((0.25, 0.25), 0.5, 0.5, transform=fig.transFigure)
    fig.add_artist(tile)

    def update(index):
        tile.set_facecolor(colors[index])
        return [tile]

    try:
        movie = animation.FuncAnimation(fig, update, frames=len(colors), blit=False)
        _encode_animation(movie, target, fps=5)
    finally:
        plt.close(fig)
    with Image.open(target) as image:
        assert image.n_frames == 4
        assert image.info["loop"] == 0
        for index, rgb in enumerate([(255, 0, 0), (255, 0, 0), (0, 0, 255), (0, 128, 0)]):
            image.seek(index)
            assert image.info["duration"] == 200
            assert image.convert("RGB").getpixel((40, 40)) == rgb


def test_quality_save_writes_decodable_portable_mp4(tmp_path: Path) -> None:
    target = tmp_path / "portable.mp4"
    times = np.arange(3, dtype=float)
    metadata = artifact_metadata(scenario_name="mp4_quality_save", artifact_id="portable")
    with oel_plot_context(style_name="oel_dark", metadata=metadata):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title("Portable MP4 fixture")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Value")
        (line,) = ax.plot([], [])
        fig.tight_layout(rect=(0.02, 0.07, 0.98, 0.96))

        def update(index: int):
            line.set_data(times[: index + 1], np.sin(times[: index + 1]))
            return [line]

        movie = animation.FuncAnimation(fig, update, frames=3, interval=200, blit=False)
        report = save_animation_with_quality(
            movie,
            fig,
            target,
            update=update,
            frame_values=range(3),
            frame_times_s=times,
            fps=5,
            camera_policy="fixed",
            metadata=metadata,
            artifact_id="portable",
            style_name="oel_dark",
            format_limits={(0, "x"): (0.0, 2.0), (0, "y"): (-1.0, 1.0)},
        )
        plt.close(fig)

    assert report.automated_status == "passed"
    assert report.encoding.format == "mp4"
    assert report.encoding.decode_ok is True
    assert report.encoding.frame_count == 3
    assert report.encoding.width_px == 400
    assert report.encoding.height_px == 300


def test_odd_dpi_review_mp4_matches_planned_even_dimensions(tmp_path: Path) -> None:
    _write_review_store(tmp_path, samples=2)
    spec = ReviewAnimationSpec("relative_position_ric_2d", "odd_dpi", fps=5, dpi=77)
    plan = plan_review_animation(tmp_path, spec)
    artifact = render_review_animation(
        tmp_path, spec, animation_plan_id=plan["animation_plan_id"],
        path=tmp_path / "odd_dpi.mp4", record=False,
    )
    encoding = artifact.qa["encoding"]
    assert encoding["decode_ok"] and encoding["frame_count"] == 2
    assert encoding["width_px"] == plan["resource_estimate"]["width_px"] == 1156
    assert encoding["height_px"] == plan["resource_estimate"]["height_px"] == 370


def test_review_animation_plan_render_and_stale_plan_boundary(tmp_path: Path) -> None:
    _write_review_store(tmp_path)
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        conn.executemany(
            "INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?)",
            [
                (-1.0, "chaser", "target", None, 1.0, 1.0),
                (0.5, "chaser", "target", 1.0, None, 1.0),
                (7.0, "chaser", "target", 1.0, 1.0, None),
            ],
        )
    spec = ReviewAnimationSpec(
        recipe_id="relative_position_ric_2d",
        artifact_id="agent_ric",
        style_name="oel_light",
        file_format="gif",
        fps=5.0,
        camera_policy="fit_history",
    )
    plan = plan_review_animation(tmp_path, spec)

    assert plan["status"] == "planned"
    assert plan["render_ready"] is True
    assert plan["render_authorized"] is False
    assert plan["row_count"] == 10
    assert plan["source_frame_count"] == plan["render_frame_count"] == 7
    artifact = render_review_animation(
        tmp_path,
        spec,
        animation_plan_id=plan["animation_plan_id"],
        path=tmp_path / "review" / "animations" / "agent_ric.gif",
    )
    assert artifact.path.is_file()
    assert artifact.contact_sheet_path.is_file()
    assert artifact.quality_receipt_path.is_file()
    assert artifact.qa["automated_status"] == "passed"
    assert artifact.qa["encoding"]["frame_count"] == 7
    assert artifact.qa["source"]["frame_plan"]["frame_times_s"] == list(range(7))
    generated = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    assert generated["artifacts"][-1]["artifact_type"] == "animation"

    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        conn.execute(
            "INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?)",
            (8.0, "chaser", "target", 0.0, 1.4, 0.0),
        )
    with pytest.raises(ValueError, match="stale or does not match"):
        render_review_animation(
            tmp_path,
            spec,
            animation_plan_id=plan["animation_plan_id"],
            path=tmp_path / "review" / "animations" / "stale.gif",
        )


def test_review_animation_flags_one_complete_ric_sample_as_not_ready(tmp_path: Path) -> None:
    _write_review_store(tmp_path, samples=1)
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        conn.execute(
            "INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?)",
            (1.0, "chaser", "target", None, 1.0, 1.0),
        )
    spec = ReviewAnimationSpec(recipe_id="relative_position_ric_2d", artifact_id="single_sample")
    plan = plan_review_animation(tmp_path, spec)
    assert plan["row_count"] == 2
    assert plan["source_frame_count"] == plan["render_frame_count"] == 1
    assert plan["render_ready"] is False
    assert any("two distinct times" in warning for warning in plan["warnings"])
    path = tmp_path / "review" / "animations" / "single_sample.mp4"
    with pytest.raises(ValueError, match="two distinct time samples"):
        render_review_animation(tmp_path, spec, animation_plan_id=plan["animation_plan_id"], path=path)
    assert not path.exists()


def test_review_animation_follow_camera_keeps_markers_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_review_store(tmp_path, samples=0)
    frame_times = [100000.0123, 100000.0246, 100003.25]
    rows = [
        (time, f"survey-{index}", "reference", offset, offset + shift, -offset)
        for time, shift in zip(frame_times, [0.0, 20.0, -30.0], strict=True)
        for index, offset in enumerate([0.0, 1.0, 100.0])
    ]
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        conn.executemany("INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?)", rows)

    save_animation = animation_rendering.save_animation_with_quality
    draw_text = ImageDraw.ImageDraw.text
    captions = []

    def inspect_contact_sheet_caption(draw, position, caption, **kwargs):
        captions.append(caption)
        return draw_text(draw, position, caption, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", inspect_contact_sheet_caption)

    def inspect_and_save(movie, fig, path, **kwargs):
        camera_spans = []
        annotations = []
        for frame in kwargs["frame_values"]:
            kwargs["update"](frame)
            fig.canvas.draw()
            camera_spans.append([])
            for axis in fig.get_axes():
                camera_spans[-1].extend([np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim())])
                markers = [line for line in axis.lines if line.get_marker() == "o"]
                assert len(markers) == 3
                for marker in markers:
                    position = axis.transData.transform((marker.get_xdata()[0], marker.get_ydata()[0]))
                    assert axis.bbox.contains(*position)
            time_text = next(text for text in fig.texts if text.get_gid() == "oel_animation_time")
            annotations.append(time_text.get_text())

        assert np.allclose(camera_spans, camera_spans[0])
        assert annotations == [
            "Sim time: 100000.0123 s",
            "Sim time: 100000.0246 s",
            "Sim time: 100003.2500 s",
        ]
        return save_animation(movie, fig, path, **kwargs)

    monkeypatch.setattr(animation_rendering, "save_animation_with_quality", inspect_and_save)
    spec = ReviewAnimationSpec(
        recipe_id="relative_position_ric_2d",
        artifact_id="follow_survey",
        style_name="oel_light",
        file_format="gif",
        fps=5.0,
        camera_policy="follow",
    )
    plan = plan_review_animation(tmp_path, spec)
    artifact = render_review_animation(
        tmp_path,
        spec,
        animation_plan_id=plan["animation_plan_id"],
        path=tmp_path / "follow_survey.gif",
        record=False,
    )
    assert artifact.qa["automated_status"] == "passed"
    assert artifact.qa["encoding"]["frame_count"] == len(frame_times)
    assert captions == [f"frame {ordinal}   t={time!r} s" for ordinal, time in enumerate(frame_times)]


def test_capsule_only_animation_plan_is_stable_and_provenance_is_durable(tmp_path: Path) -> None:
    _write_review_store(tmp_path)
    create_evidence_capsule(tmp_path / "review" / "run.sqlite", remove_original=True)
    spec = ReviewAnimationSpec(
        recipe_id="relative_position_ric_2d",
        artifact_id="capsule_ric",
        file_format="gif",
        fps=5.0,
    )

    first = plan_review_animation(tmp_path, spec)
    second = plan_review_animation(tmp_path, spec)
    assert first["animation_plan_id"] == second["animation_plan_id"]
    artifact = render_review_animation(
        tmp_path,
        spec,
        animation_plan_id=first["animation_plan_id"],
        path=tmp_path / "review" / "animations" / "capsule_ric.gif",
    )
    assert artifact.path.is_file()
    index_path = tmp_path / "review" / "generated_artifacts.json"
    generated = json.loads(index_path.read_text(encoding="utf-8"))
    row = generated["artifacts"][-1]
    assert row["review_store"]["relative_path"] == "review/run.sqlite"
    assert row["review_store"]["storage"] == "sqlite_gzip_capsule"


@pytest.mark.parametrize(("samples", "fps", "max_frames"), [(650, 10, 300), (600, 10, 300), (1200, 30, 600)])
def test_review_animation_planner_increases_stride_to_resource_limit(
    tmp_path: Path, samples: int, fps: int, max_frames: int,
) -> None:
    _write_review_store(tmp_path, samples=samples)
    spec = ReviewAnimationSpec(
        recipe_id="relative_position_ric_2d",
        artifact_id="bounded",
        fps=fps,
    )

    plan = plan_review_animation(tmp_path, spec)

    assert plan["source_frame_count"] == samples
    assert plan["render_frame_count"] <= max_frames
    assert plan["effective_frame_stride"] > 1
    assert plan["encoded_duration_s"] <= 30.0
    indices, stride = select_bounded_animation_frames(samples, fps=fps, frame_stride=1)
    assert (indices[0], indices[-1]) == (0, samples - 1)
    assert stride == plan["effective_frame_stride"]


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_review_animation_rejects_gif_rates_outside_encoder_tolerance(fps: int) -> None:
    with pytest.raises(ValueError, match="GIF cannot represent .* fps"):
        ReviewAnimationSpec("relative_position_ric_2d", "unsupported_gif", file_format="gif", fps=fps)


@pytest.mark.parametrize("fps", [10, 20, 24, 25])
def test_review_animation_accepts_gif_rates_within_encoder_tolerance(fps: int) -> None:
    assert ReviewAnimationSpec("relative_position_ric_2d", "supported_gif", file_format="gif", fps=fps).fps == fps


@pytest.mark.parametrize("multi_object", [False, True])
def test_ground_track_dateline_split_preserves_sample_times_and_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi_object: bool,
) -> None:
    times = np.array([0.0123, 0.0246, 7.5])
    crossing_lon = np.array([179.0, -179.0, -178.0])
    other_lon = np.array([40.0, 42.0, 47.5])
    lat = np.array([10.0, 11.0, 12.0])
    captured: dict[str, object] = {}

    def capture_animation(_animation, _fig, _path, *, update, frame_values, frame_times_s, **_kwargs):
        captured["times"] = frame_times_s
        captured["time_labels"] = [update(frame)[-1].get_text() for frame in frame_values]
        captured["frames"] = [
            [tuple(artist.get_xdata()) for artist in update(frame) if hasattr(artist, "get_xdata")]
            for frame in frame_values
        ]

    monkeypatch.setattr(ground_track_plots.animation, "FuncAnimation", lambda *_a, **_kw: None)
    monkeypatch.setattr(ground_track_plots, "save_animation_with_quality", capture_animation)
    kwargs = dict(mode="save", out_path=str(tmp_path / "crossing.gif"), draw_earth_map=False)
    if multi_object:
        monkeypatch.setattr(
            ground_track_plots, "ground_track_from_eci_history",
            lambda history, **_kwargs: (history[:, 1], history[:, 0], np.zeros(times.size)),
        )
        ground_track_plots.animate_multi_ground_track(
            t_s=times,
            truth_hist_by_object={
                "sat_crossing": np.column_stack((crossing_lon, lat, np.zeros(times.size))),
                "sat_other": np.column_stack((other_lon, lat, np.zeros(times.size))),
            },
            **kwargs,
        )
    else:
        animate_ground_track(lon_deg=crossing_lon, lat_deg=lat, t_s=times, **kwargs)

    assert captured["times"] == tuple(times)
    assert captured["time_labels"] == ["Sim t: 0.0123 s", "Sim t: 0.0246 s", "Sim t: 7.5000 s"]
    frames = captured["frames"]
    np.testing.assert_array_equal(frames[1][0], [179.0, np.nan, -179.0])
    assert [frame[1] for frame in frames] == [(lon,) for lon in crossing_lon]
    if multi_object:
        assert [frame[3] for frame in frames] == [(lon,) for lon in other_lon]


def test_ground_track_label_rounds_utc_seconds_and_carries_midnight() -> None:
    from sim.plotting.ground_track_plots import _ground_track_time_label

    # This single-float JD represents the intended 18:57:45 a few microseconds early.
    start = 2461379.5 + (18 * 3600 + 57 * 60 + 45) / 86400
    label = _ground_track_time_label(0.0, jd_utc_start=start, decimal_places=1, width=4)
    assert "18:57:45" in label
    midnight = _ground_track_time_label(86399.9, jd_utc_start=2460310.5, decimal_places=1, width=4)
    assert "2024-01-02 00:00:00" in midnight


def test_ground_track_animation_rejects_mismatched_sample_times() -> None:
    with pytest.raises(ValueError, match="t_s length must match"):
        animate_ground_track(
            lon_deg=np.array([0.0, 1.0, 2.0]),
            lat_deg=np.array([0.0, 1.0, 2.0]),
            t_s=np.array([0.0, 1.0]),
        )


def test_review_animation_refuses_truncated_evidence(tmp_path: Path) -> None:
    _write_review_store(tmp_path, samples=8)
    spec = ReviewAnimationSpec(
        recipe_id="relative_position_ric_2d",
        artifact_id="truncated",
        file_format="gif",
        fps=5.0,
        max_rows=3,
    )
    plan = plan_review_animation(tmp_path, spec)

    assert plan["truncated"] is True
    assert plan["render_ready"] is False
    with pytest.raises(ValueError, match="query is truncated"):
        render_review_animation(
            tmp_path,
            spec,
            animation_plan_id=plan["animation_plan_id"],
            path=tmp_path / "review" / "animations" / "truncated.gif",
        )


def test_pilot_ground_track_animation_emits_quality_bundle(tmp_path: Path) -> None:
    target = tmp_path / "ground.gif"

    animate_ground_track(
        np.array([-20.0, -5.0, 10.0, 25.0]),
        np.array([0.0, 5.0, 10.0, 15.0]),
        t_s=np.array([0.0, 1.0, 2.0, 3.0]),
        mode="save",
        out_path=str(target),
        fps=5.0,
        draw_earth_map=False,
    )

    receipt = json.loads(target.with_suffix(".quality.json").read_text(encoding="utf-8"))
    assert receipt["automated_status"] == "passed"
    assert receipt["camera_policy"] == "fixed"
    assert target.with_suffix(".contact-sheet.png").is_file()


def test_interactive_playback_waits_for_the_next_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    from sim.plotting import capability_common

    clock = [0.0]
    seen = []

    def pause(seconds):
        clock[0] += seconds

    fig = plt.figure()
    monkeypatch.setattr(capability_common, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(plt, "pause", pause)
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(fig, "show", lambda: None)
    monkeypatch.setattr(fig.canvas, "draw_idle", lambda: None)
    try:
        capability_common._play_interactive_animation(
            fig, update=lambda index: seen.append((index, clock[0])), frame_count=3, interval_ms=125,
        )
    finally:
        plt.close(fig)
    np.testing.assert_allclose(seen, [(0, 0.0), (1, 0.125), (2, 0.25)], atol=0.001)


def test_pilot_ric_animation_uses_stable_follow_camera(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "ric.gif"
    relative = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.3, 0.0],
            [0.2, 0.6, 0.1],
            [0.3, 0.9, 0.1],
        ],
        dtype=float,
    )
    monkeypatch.setattr(
        "sim.plotting.trajectory_animations._trajectory_in_frame",
        lambda **_kwargs: relative.copy(),
    )

    animate_multi_ric_2d_projections(
        np.array([0.0, 1.0, 2.0, 3.0]),
        {"chaser": np.zeros((4, 14), dtype=float)},
        frame="ric_rect",
        reference_truth_hist=np.zeros((4, 14), dtype=float),
        planes=["ri"],
        mode="save",
        out_path=str(target),
        fps=5.0,
    )

    receipt = json.loads(target.with_suffix(".quality.json").read_text(encoding="utf-8"))
    assert receipt["automated_status"] == "passed"
    assert receipt["camera_policy"] == "follow"
    camera_check = next(item for item in receipt["checks"] if item["check_id"] == "camera_policy_stable")
    assert camera_check["passed"] is True


def test_prism_playback_uses_selected_sample_cadence(monkeypatch: pytest.MonkeyPatch) -> None:
    from sim.plotting import prism_animations

    intervals = []
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(
        animation, "FuncAnimation", lambda *args, **kwargs: intervals.append((kwargs["frames"], kwargs["interval"])),
    )
    times = np.arange(7, dtype=float)
    state = np.tile([7000.0, 0, 0, 0, 7.5, 0, 1, 0, 0, 0], (times.size, 1))
    histories = {"target": state, "chaser": state.copy()}
    for renderer in (
        prism_animations.animate_multi_rectangular_prism_ric_curv,
        prism_animations.animate_side_by_side_rectangular_prism_ric_attitude,
    ):
        renderer(times, histories, frame_stride=3, speed_multiple=2.0)

    assert intervals == [(3, 1500.0), (3, 1500.0)]


def test_mcp_animation_plan_and_render_are_content_bound(tmp_path: Path) -> None:
    _write_review_store(tmp_path)
    handlers = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(write_approval_ids=frozenset({"animation-write"})),
    )
    arguments = {
        "output_dir": str(tmp_path),
        "recipe_id": "relative_position_ric_2d",
        "artifact_id": "mcp_ric",
        "style": "oel_light",
        "format": "gif",
        "fps": 5,
        "frame_stride": 1,
        "camera_policy": "fit_history",
        "handling": {"marking": "PUBLIC", "release_scope": "public"},
    }

    planned = handlers.plan_review_animation(**arguments)
    assert planned["status"] == "completed"
    rendered = handlers.render_review_animation(
        **arguments,
        animation_plan_id=planned["result"]["animation_plan_id"],
        approval={"approval_id": "animation-write", "scope": "write"},
    )

    assert rendered["status"] == "completed"
    assert rendered["effects"] == {
        "reads": True,
        "writes": True,
        "executes": False,
        "external_communication": False,
    }
    assert rendered["result"]["artifact"]["qa"]["automated_status"] == "passed"
    assert Path(rendered["result"]["manifest_path"]).is_file()


def _write_atmospheric_review_store(root: Path, *, samples: int = 5) -> None:
    review_dir = root / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(review_dir / "run.sqlite") as conn:
        conn.execute("CREATE TABLE run_metadata (scenario_name TEXT)")
        conn.execute("INSERT INTO run_metadata VALUES ('atmospheric_fixture')")
        conn.execute(
            "CREATE TABLE object_state (sample_index INTEGER, time_s REAL, object_id TEXT, "
            "pos_x_eci_km REAL, pos_y_eci_km REAL, pos_z_eci_km REAL, "
            "vel_x_eci_km_s REAL, vel_y_eci_km_s REAL, vel_z_eci_km_s REAL, "
            "quat_w REAL, quat_x REAL, quat_y REAL, quat_z REAL, mass_kg REAL)"
        )
        conn.execute(
            "CREATE TABLE aerodynamic_heating (sample_index INTEGER, time_s REAL, object_id TEXT, "
            "metric_name TEXT, value REAL, units TEXT)"
        )
        conn.execute(
            "CREATE TABLE thrust (sample_index INTEGER, time_s REAL, object_id TEXT, "
            "accel_x_eci_km_s2 REAL, accel_y_eci_km_s2 REAL, accel_z_eci_km_s2 REAL, "
            "accel_norm_km_s2 REAL, burn_active INTEGER)"
        )
        for index in range(samples):
            time_s = float(index)
            conn.execute(
                "INSERT INTO object_state VALUES (?, ?, 'vehicle', ?, ?, 0, 0, 7.5, 0, 1, 0, 0, 0, 200)",
                (index, time_s, 7000.0 - 0.1 * index, 10.0 * index),
            )
            for name, value, units in (("heat_rate_w_m2", 100.0 * index, "W/m^2"), ("density_kg_m3", 1e-9, "kg/m^3")):
                conn.execute("INSERT INTO aerodynamic_heating VALUES (?, ?, 'vehicle', ?, ?, ?)",
                             (index, time_s, name, value, units))
            conn.execute("INSERT INTO thrust VALUES (?, ?, 'vehicle', 0, 0, 0, ?, ?)",
                         (index, time_s, 0.01 if index == 1 else 0.0, int(index == 1)))


@pytest.mark.parametrize("stride, omitted", [(1, False), (2, True)])
def test_atmospheric_pass_warns_when_sampling_skips_a_burn(tmp_path: Path, stride: int, omitted: bool):
    _write_atmospheric_review_store(tmp_path)
    spec = ReviewAnimationSpec("atmospheric_pass_3d", "burn", fps=20, frame_stride=stride)
    portable = tmp_path / "burn.json"
    portable.write_text(json.dumps({
        "schema_version": "oel.atmospheric_pass.v1",
        "samples": [
            {"time_s": i, "position_eci_km": [7000, i, 0], "velocity_eci_km_s": [0, 7.5, 0],
             "burn_active": i == 1}
            for i in range(5)
        ],
    }))
    for plan in (plan_review_animation(tmp_path, spec), plan_portable_atmospheric_pass(portable, spec)):
        assert plan["render_ready"]
        assert any("omits an entire recorded burn" in message for message in plan["warnings"]) is omitted


def test_atmospheric_pass_recipe_has_long_policy_and_bounded_external_loader(tmp_path: Path) -> None:
    _write_atmospheric_review_store(tmp_path)
    evidence = tmp_path / "atmospheric.json"
    samples = []
    for index in range(5):
        samples.append({
            "time_s": float(index),
            "position_eci_km": [7000.0 - 0.1 * index, 10.0 * index, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
            "attitude_quat_bn": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 200.0,
            "burn_active": index == 1,
            "heat_rate_w_m2": 100.0 * index,
            "temperatures_k": {"windward": 300.0 + index},
        })
    evidence.write_text(json.dumps({"schema_version": "oel.atmospheric_pass.v1", "samples": samples}))
    spec = ReviewAnimationSpec(
        recipe_id="atmospheric_pass_3d", artifact_id="atmospheric_fixture", fps=2,
        file_format="gif", max_rows=20, extra={"evidence_path": str(evidence)},
    )
    planned = plan_review_animation(tmp_path, spec)
    assert planned["render_ready"] is True
    assert planned["encoded_duration_s"] == 2.5
    assert planned["resource_estimate"]["maximum_duration_s"] == 60.0
    assert planned["recipe"]["renderer_id"] == "atmospheric_pass_2d"
    assert planned["recipe"]["recipe_version"] == 1


def test_portable_atmospheric_pass_plan_binds_evidence_digest(tmp_path: Path) -> None:
    evidence = tmp_path / "atmospheric.json"
    evidence.write_text(json.dumps({
        "schema_version": "oel.atmospheric_pass.v1",
        "samples": [
            {
                "time_s": float(index),
                "position_eci_km": [7000.0 - index, 10.0 * index, 0.0],
                "velocity_eci_km_s": [0.0, 7.5, 0.0],
                "attitude_quat_bn": [1.0, 0.0, 0.0, 0.0],
            }
            for index in range(3)
        ],
    }))
    spec = ReviewAnimationSpec("atmospheric_pass_3d", "portable", fps=2, max_rows=10)
    planned = plan_portable_atmospheric_pass(evidence, spec)
    assert planned["render_ready"] is True
    assert planned["evidence_sha256"]
    assert planned["animation_plan_id"].startswith("oel-review-animation-plan-v1:")


def test_mcp_atmospheric_pass_accepts_authorized_portable_evidence(tmp_path: Path) -> None:
    evidence = tmp_path / "entry-study.json"
    evidence.write_text(json.dumps({
        "schema_version": "oel.atmospheric_pass.v1",
        "samples": [
            {
                "time_s": float(index),
                "position_eci_km": [7000.0 - index, 10.0 * index, 0.0],
                "velocity_eci_km_s": [0.0, 7.5, 0.0],
                "attitude_quat_bn": [1.0, 0.0, 0.0, 0.0],
            }
            for index in range(3)
        ],
    }))
    output = tmp_path / "animation-output"
    output.mkdir()
    handlers = PublicOELMCPHandlers(read_roots=(tmp_path,), write_roots=(tmp_path,))
    planned = handlers.plan_review_animation(
        output_dir=str(output),
        evidence_path=str(evidence),
        recipe_id="atmospheric_pass_3d",
        artifact_id="portable_mcp",
        format="gif",
        fps=2,
        max_rows=10,
        handling={"marking": "PUBLIC", "release_scope": "public"},
    )
    assert planned["status"] == "completed"
    assert planned["result"]["render_ready"] is True
    assert planned["result"]["evidence_path"] == str(evidence.resolve())


def test_atmospheric_pass_review_animation_renders_with_plume_and_contact_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_atmospheric_review_store(tmp_path)
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        for table in ("object_state", "thrust", "aerodynamic_heating"):
            conn.execute(f"UPDATE {table} SET time_s = sample_index * 0.03125")
    save_animation = animation_rendering.save_animation_with_quality
    labels = []

    def inspect_and_save(movie, fig, path, **kwargs):
        for frame in kwargs["frame_values"]:
            artists = kwargs["update"](frame)
            labels.append(artists[-1].get_text().split(" s    ALT")[0])
        return save_animation(movie, fig, path, **kwargs)

    monkeypatch.setattr(animation_rendering, "save_animation_with_quality", inspect_and_save)
    spec = ReviewAnimationSpec(
        recipe_id="atmospheric_pass_3d", artifact_id="atmospheric_fixture", fps=2,
        file_format="gif", max_rows=20, dpi=72,
    )
    planned = plan_review_animation(tmp_path, spec)
    target = tmp_path / "review" / "atmospheric.gif"
    artifact = render_review_animation(tmp_path, spec, animation_plan_id=planned["animation_plan_id"],
                                       path=target, record=False)
    assert artifact.qa["automated_status"] == "passed"
    assert target.is_file()
    assert artifact.contact_sheet_path.is_file()
    assert artifact.quality_receipt_path.is_file()
    assert labels == ["t + 0.00000", "t + 0.03125", "t + 0.06250", "t + 0.09375", "t + 0.12500"]


@pytest.mark.parametrize("delays", [None, [100, 300], [200, 200]])
def test_gif_verification_checks_each_frame_delay(tmp_path: Path, delays):
    from PIL import Image

    from sim.plotting.animation_quality import verify_animation_encoding

    path = tmp_path / "timing.gif"
    options = {} if delays is None else {"duration": delays}
    first = Image.new("RGB", (2, 2), "red")
    first.save(path, save_all=True, append_images=[Image.new("RGB", (2, 2), "blue")], **options)
    report = verify_animation_encoding(path, expected_frames=2, expected_fps=5.0)
    if delays == [200, 200]:
        assert report.decode_ok and report.fps == 5.0
    else:
        assert not report.decode_ok and "delay" in report.error

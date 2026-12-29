"""Professional, evidence-bound rendering for supported review animations."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sim.plotting.animation_quality import (
    animation_quality_policy_for_recipe,
    animation_time_decimal_places,
    fixed_time_text_width,
    format_animation_time,
    save_animation_with_quality,
)
from sim.plotting.style import artifact_metadata, oel_plot_context
from sim.review.animation_planning import (
    ReviewAnimationSpec,
    _atmospheric_burn_arrays,
    _finite_atmospheric_sample,
    _finite_ric_sample,
    review_animation_frame_plan,
)
from sim.review.animation_recipes import ReviewAnimationRecipe
from sim.review.plotting import _lexical_relative_path, _logical_artifact_path, _relative_pair_label
from sim.review.workspace import ReviewQueryResult, ReviewWorkspace
from sim.runtime_environment import configure_headless_runtime
from sim.utils.figure_size import cap_figsize


@dataclass(frozen=True)
class ReviewAnimationArtifact:
    artifact_id: str
    path: Path
    relative_path: str
    contact_sheet_path: Path
    quality_receipt_path: Path
    row_count: int
    truncated: bool
    spec: ReviewAnimationSpec
    qa: dict[str, Any]
    # ``path`` and companion paths remain physical staging paths for encoder
    # QA and cleanup.  Logical paths are persisted in receipts and manifests.
    logical_path: Path | None = None
    logical_contact_sheet_path: Path | None = None
    logical_quality_receipt_path: Path | None = None


def render_review_animation_artifact(
    workspace: ReviewWorkspace,
    recipe: ReviewAnimationRecipe,
    result: ReviewQueryResult,
    spec: ReviewAnimationSpec,
    *,
    path: str | Path,
    record: bool = True,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
    _staging_call: bool = False,
) -> ReviewAnimationArtifact:
    if recipe.renderer_id not in {"ric_rectangular_2d", "atmospheric_pass_2d"}:
        raise ValueError(f"Unsupported review animation renderer_id '{recipe.renderer_id}'.")
    active_writer = writer or _current_output_writer()
    if writer is None and active_writer is not None and not _staging_call:
        logical_target = Path(path)
        logical_contact_sheet = logical_target.with_suffix(".contact-sheet.png")
        logical_quality_receipt = logical_target.with_suffix(".quality.json")
        from sim.security.output_writes import staged_output_file

        with staged_output_file(logical_target) as staged_target:
            artifact = render_review_animation_artifact(
                workspace,
                recipe,
                result,
                spec,
                path=staged_target,
                record=False,
                logical_output_dir=logical_target.parent,
                _staging_call=True,
            )
            with staged_output_file(logical_contact_sheet) as staged_contact_sheet:
                shutil.copyfile(artifact.contact_sheet_path, staged_contact_sheet)
            with staged_output_file(logical_quality_receipt) as staged_quality_receipt:
                shutil.copyfile(artifact.quality_receipt_path, staged_quality_receipt)
        artifact = replace(
            artifact,
            path=logical_target,
            relative_path=_relative_to_output(workspace, logical_target),
            contact_sheet_path=logical_contact_sheet,
            quality_receipt_path=logical_quality_receipt,
            logical_path=logical_target,
            logical_contact_sheet_path=logical_contact_sheet,
            logical_quality_receipt_path=logical_quality_receipt,
        )
        if record:
            record_generated_animation(
                workspace,
                artifact,
                recipe=recipe,
                writer=active_writer,
                logical_output_dir=Path(active_writer.logical_root),
            )
        return artifact
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    logical_target = _logical_artifact_path(
        target,
        writer=writer,
        logical_output_dir=logical_output_dir,
    )
    logical_contact_sheet = logical_target.with_suffix(".contact-sheet.png")
    logical_quality_receipt = logical_target.with_suffix(".quality.json")
    if recipe.renderer_id == "atmospheric_pass_2d":
        return _render_atmospheric_pass_artifact(
            workspace,
            recipe,
            result,
            spec,
            target=target,
            logical_target=logical_target,
            logical_contact_sheet=logical_contact_sheet,
            logical_quality_receipt=logical_quality_receipt,
            writer=writer,
            logical_output_dir=logical_output_dir,
            record=record,
        )
    frame_plan = review_animation_frame_plan(result, spec)
    frame_times = np.asarray(frame_plan["frame_times_s"], dtype=float)
    if frame_times.size < 2:
        raise ValueError("Review animation requires at least two distinct time samples.")
    grouped = _group_ric_evidence(result)
    if not grouped:
        raise ValueError("Review animation contains no finite rectangular-RIC evidence.")

    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import animation

    artifact_id = spec.artifact_id or recipe.artifact_id
    scenario_name = _scenario_name(workspace)
    metadata = artifact_metadata(scenario_name=scenario_name, artifact_id=artifact_id)
    palette = ("#38BDF8", "#F59E0B", "#A78BFA", "#34D399", "#FB7185")
    planes = (
        (1, 0, "I-R Projection", "In-track, I (km)", "Radial, R (km)"),
        (1, 2, "I-C Projection", "In-track, I (km)", "Cross-track, C (km)"),
        (2, 0, "C-R Projection", "Cross-track, C (km)", "Radial, R (km)"),
    )
    camera = _camera_plan(grouped, frame_times, planes=planes, camera_policy=spec.camera_policy)
    decimal_places = animation_time_decimal_places(frame_times)
    time_width = fixed_time_text_width(frame_times, decimal_places=decimal_places)

    with oel_plot_context(style_name=spec.style_name, metadata=metadata):
        fig, axes_array = plt.subplots(1, 3, figsize=cap_figsize(15.0, 4.8), dpi=spec.dpi)
        axes = list(np.asarray(axes_array, dtype=object).reshape(-1))
        line_by_plane_pair: dict[tuple[int, str], Any] = {}
        dot_by_plane_pair: dict[tuple[int, str], Any] = {}
        for plane_index, (_x_index, _y_index, title, x_label, y_label) in enumerate(planes):
            ax = axes[plane_index]
            ax.set_title(title)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.3)
            initial_limits = camera["limits"][plane_index][0]
            ax.set_xlim(*initial_limits[0])
            ax.set_ylim(*initial_limits[1])
            ax.set_aspect("equal", adjustable="box")
            for pair_index, pair_id in enumerate(sorted(grouped)):
                color = palette[pair_index % len(palette)]
                (line,) = ax.plot([], [], linewidth=1.4, color=color, label=pair_id)
                (dot,) = ax.plot([], [], marker="o", markersize=4.5, color=color)
                line_by_plane_pair[(plane_index, pair_id)] = line
                dot_by_plane_pair[(plane_index, pair_id)] = dot

        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.035),
                ncol=min(len(labels), 5),
                frameon=True,
            )
        fig.suptitle(recipe.title, x=0.02, y=0.985, ha="left", va="top", fontsize=12)
        time_text = fig.text(
            0.98,
            0.985,
            "",
            ha="right",
            va="top",
            fontsize=9,
            family="monospace",
            gid="oel_animation_time",
        )
        fig.tight_layout(rect=(0.01, 0.105, 0.99, 0.92))

        def update(frame_ordinal: int) -> list[Any]:
            ordinal = int(frame_ordinal)
            time_now = float(frame_times[ordinal])
            artists: list[Any] = []
            for plane_index, (x_index, y_index, _title, _x_label, _y_label) in enumerate(planes):
                ax = axes[plane_index]
                x_limits, y_limits = camera["limits"][plane_index][ordinal]
                ax.set_xlim(*x_limits)
                ax.set_ylim(*y_limits)
                for pair_id, pair in grouped.items():
                    end = int(np.searchsorted(pair[:, 0], time_now, side="right"))
                    if end <= 0:
                        line_by_plane_pair[(plane_index, pair_id)].set_data([], [])
                        dot_by_plane_pair[(plane_index, pair_id)].set_data([], [])
                    else:
                        line_by_plane_pair[(plane_index, pair_id)].set_data(
                            pair[:end, 1 + x_index], pair[:end, 1 + y_index]
                        )
                        dot_by_plane_pair[(plane_index, pair_id)].set_data(
                            [pair[end - 1, 1 + x_index]], [pair[end - 1, 1 + y_index]]
                        )
                    artists.extend(
                        [line_by_plane_pair[(plane_index, pair_id)], dot_by_plane_pair[(plane_index, pair_id)]]
                    )
            time_value = format_animation_time(
                time_now,
                decimal_places=decimal_places,
                width=time_width,
            )
            time_text.set_text(f"Sim time: {time_value} s")
            artists.append(time_text)
            return artists

        animation_obj = animation.FuncAnimation(
            fig,
            update,
            frames=int(frame_times.size),
            interval=1000.0 / float(spec.fps),
            blit=False,
        )
        format_limits = {
            (plane_index, "x"): tuple(camera["format_limits"][plane_index][0])
            for plane_index in range(len(planes))
        }
        format_limits.update(
            {
                (plane_index, "y"): tuple(camera["format_limits"][plane_index][1])
                for plane_index in range(len(planes))
            }
        )
        source = {
            "review_store": _review_store_identity(workspace),
            "query_sha256": hashlib.sha256(recipe.sql.encode("utf-8")).hexdigest(),
            "recipe_id": recipe.recipe_id,
            "recipe_version": recipe.recipe_version,
            "renderer_id": recipe.renderer_id,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "frame_plan": frame_plan,
        }
        try:
            report = save_animation_with_quality(
                animation_obj,
                fig,
                target,
                update=update,
                frame_values=tuple(range(int(frame_times.size))),
                frame_times_s=tuple(float(value) for value in frame_times),
                fps=spec.fps,
                camera_policy=spec.camera_policy,
                metadata=metadata,
                artifact_id=artifact_id,
                style_name=spec.style_name,
                format_limits=format_limits,
                key_frame_indices=_extrema_frame_indices(grouped, frame_times),
                source=source,
                logical_contact_sheet_path=logical_contact_sheet,
                logical_quality_receipt_path=logical_quality_receipt,
            )
        finally:
            plt.close(fig)

    artifact = ReviewAnimationArtifact(
        artifact_id=artifact_id,
        path=target,
        relative_path=_relative_to_output(workspace, logical_target),
        contact_sheet_path=target.with_suffix(".contact-sheet.png"),
        quality_receipt_path=target.with_suffix(".quality.json"),
        row_count=result.row_count,
        truncated=result.truncated,
        spec=spec,
        qa=report.to_dict(),
        logical_path=logical_target,
        logical_contact_sheet_path=logical_contact_sheet,
        logical_quality_receipt_path=logical_quality_receipt,
    )
    if record:
        record_generated_animation(
            workspace,
            artifact,
            recipe=recipe,
            writer=writer,
            logical_output_dir=logical_output_dir,
        )
    return artifact


def _render_atmospheric_pass_artifact(
    workspace: ReviewWorkspace,
    recipe: ReviewAnimationRecipe,
    result: ReviewQueryResult,
    spec: ReviewAnimationSpec,
    *,
    target: Path,
    logical_target: Path,
    logical_contact_sheet: Path,
    logical_quality_receipt: Path,
    writer: Any | None,
    logical_output_dir: str | Path | None,
    record: bool,
) -> ReviewAnimationArtifact:
    """Render the bounded atmospheric-pass evidence recipe.

    The source remains a review query or a portable ``oel.atmospheric_pass.v1``
    JSON document. Derived orbital quantities are calculated only for display
    and are included in the source receipt, never written back to evidence.
    """

    frame_plan = review_animation_frame_plan(result, spec)
    frame_times = np.asarray(frame_plan["frame_times_s"], dtype=float)
    if frame_times.size < 2:
        raise ValueError("Atmospheric-pass animation requires at least two time samples.")
    rows = sorted(
        [row for row in result.rows if _finite_atmospheric_sample(row) is not None],
        key=lambda row: (str(row.get("object_id", "")), float(row["time_s"]), int(row.get("sample_index", 0))),
    )
    if not rows:
        raise ValueError("Atmospheric-pass evidence contains no finite state rows.")
    object_ids = sorted({str(row.get("object_id") or "spacecraft") for row in rows})
    if len(object_ids) != 1:
        raise ValueError("Atmospheric-pass animation supports exactly one object per evidence product.")
    object_id = object_ids[0]
    states = _atmospheric_state_arrays(rows)
    times = states["time_s"]
    if times.size < 2:
        raise ValueError("Atmospheric-pass evidence requires two distinct state times.")
    frame_indices = np.asarray(frame_plan["source_frame_indices"], dtype=int)
    decimal_places = animation_time_decimal_places(frame_times)
    time_width = fixed_time_text_width(frame_times, decimal_places=decimal_places)
    # One orbital-plane basis makes the small plane rotation visible while
    # preserving the ECI state in the source evidence.
    r = states["position"]
    v = states["velocity"]
    h = np.cross(r[0], v[0])
    h_norm = max(float(np.linalg.norm(h)), 1.0e-12)
    plane_normal = h / h_norm
    x_basis = r[0] / max(float(np.linalg.norm(r[0])), 1.0e-12)
    y_basis = np.cross(plane_normal, x_basis)
    y_basis /= max(float(np.linalg.norm(y_basis)), 1.0e-12)
    xy = np.column_stack((r @ x_basis, r @ y_basis))
    altitude_derived = np.linalg.norm(r, axis=1) - 6378.137
    altitude = _prefer_recorded(states.get("altitude_km"), altitude_derived)
    eccentricity_derived = np.asarray(
        [_orbital_eccentricity(rr, vv) for rr, vv in zip(r, v)], dtype=float
    )
    eccentricity = _prefer_recorded(states.get("eccentricity"), eccentricity_derived)
    plane_change_derived = np.degrees(
        np.arccos(np.clip(np.sum(np.cross(r, v) * h[None, :], axis=1) /
                           np.maximum(np.linalg.norm(np.cross(r, v), axis=1) * h_norm, 1.0e-12), -1.0, 1.0))
    )
    plane_change = _prefer_recorded(states.get("plane_change_deg"), plane_change_derived)
    heating = _finite_series(states.get("heat_rate_w_m2"), times.size, default=np.nan)
    temperature = _finite_series(states.get("temperature_k"), times.size, default=np.nan)
    mass = _finite_series(states.get("mass_kg"), times.size, default=np.nan)
    burn_known = np.isfinite(states["burn_active"])
    burn = states["burn_active"] > 0.5

    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import animation, patches


    artifact_id = spec.artifact_id or recipe.artifact_id
    metadata = artifact_metadata(scenario_name=object_id, artifact_id=artifact_id)
    palette = {"orbit": "#A7F3D0", "altitude": "#38BDF8", "plane": "#F59E0B", "heat": "#FB7185"}
    with oel_plot_context(style_name=spec.style_name, metadata=metadata):
        fig = plt.figure(figsize=cap_figsize(15.0, 7.8), dpi=spec.dpi)
        grid = fig.add_gridspec(2, 2, width_ratios=(1.25, 1.0), height_ratios=(1.0, 1.0),
                                left=0.045, right=0.84, bottom=0.09, top=0.84, wspace=0.30, hspace=0.40)
        orbit_ax = fig.add_subplot(grid[:, 0])
        alt_ax = fig.add_subplot(grid[0, 1])
        heat_ax = fig.add_subplot(grid[1, 1])
        orbit_ax.set_title("ECI orbital plane", loc="left")
        orbit_ax.set_xlabel("Plane X (km)")
        orbit_ax.set_ylabel("Plane Y (km)")
        orbit_ax.grid(True, alpha=0.22)
        orbit_ax.set_aspect("equal", adjustable="box")
        max_radius = max(float(np.max(np.linalg.norm(xy, axis=1))), 6378.137) * 1.08
        orbit_ax.set_xlim(-max_radius, max_radius)
        orbit_ax.set_ylim(-max_radius, max_radius)
        earth = plt.Circle((0.0, 0.0), 6378.137, color="#12263A", alpha=0.82, zorder=0)
        orbit_ax.add_patch(earth)
        (orbit_line,) = orbit_ax.plot([], [], color=palette["orbit"], linewidth=1.35, alpha=0.95)
        (vehicle_dot,) = orbit_ax.plot([], [], marker="o", markersize=6.5, color="#F8FAFC", zorder=5)
        vehicle_shape = patches.Polygon(np.zeros((3, 2)), closed=True, facecolor="#E2E8F0",
                                        edgecolor="#F8FAFC", linewidth=0.8, zorder=6)
        orbit_ax.add_patch(vehicle_shape)
        (lift_line,) = orbit_ax.plot([], [], color="#6EE7B7", linewidth=2.0, zorder=4)
        (drag_line,) = orbit_ax.plot([], [], color="#FBBF24", linewidth=1.8, zorder=4)
        (plume_line,) = orbit_ax.plot([], [], color="#93C5FD", linewidth=3.0, alpha=0.9, zorder=3)
        for key, label, color, height in (
            ("lift_eci_n", "Lift", "#6EE7B7", 0.97), ("drag_eci_n", "Drag", "#FBBF24", 0.93),
        ):
            if any(row.get(key) is not None for row in rows):
                orbit_ax.text(0.02, height, label, color=color, transform=orbit_ax.transAxes, fontsize=8, va="top")
        if np.any(burn):
            orbit_ax.text(0.02, 0.89, "Engine plume", color="#93C5FD", transform=orbit_ax.transAxes, fontsize=8, va="top")

        alt_ax.set_title("Orbit state", loc="left")
        alt_ax.set_xlabel("Simulation time (s)")
        alt_ax.set_ylabel("Altitude (km)")
        alt_ax.grid(True, alpha=0.2)
        alt_ax.set_xlim(float(times[0]), float(times[-1]))
        alt_ax.set_ylim(*_series_limits(altitude, minimum_span=1.0))
        (alt_line,) = alt_ax.plot(times, altitude, color=palette["altitude"], linewidth=1.2)
        (alt_cursor,) = alt_ax.plot([], [], marker="o", color="#F8FAFC", markersize=5)
        alt_ax2 = alt_ax.twinx()
        alt_ax2.set_ylabel("Plane change (deg)")
        alt_ax2.set_ylim(*_series_limits(plane_change, minimum_span=0.01))
        (plane_line,) = alt_ax2.plot(times, plane_change, color=palette["plane"], linewidth=1.1, alpha=0.85)
        (plane_cursor,) = alt_ax2.plot([], [], marker="o", color=palette["plane"], markersize=4)

        heat_ax.set_title("Atmospheric loads", loc="left")
        heat_ax.set_xlabel("Simulation time (s)")
        heat_ax.set_ylabel("Heat rate (kW/m²)")
        heat_ax.grid(True, alpha=0.2)
        heat_ax.set_xlim(float(times[0]), float(times[-1]))
        heat_ax.set_ylim(*_series_limits(heating / 1000.0, minimum_span=0.1))
        (heat_line,) = heat_ax.plot(times, heating / 1000.0, color=palette["heat"], linewidth=1.2)
        (heat_cursor,) = heat_ax.plot([], [], marker="o", color="#F8FAFC", markersize=5)
        heat_ax2 = heat_ax.twinx()
        heat_ax2.set_ylabel("Eccentricity")
        heat_ax2.set_ylim(*_series_limits(eccentricity, minimum_span=1.0e-4))
        (ecc_line,) = heat_ax2.plot(times, eccentricity, color="#A78BFA", linewidth=1.1, alpha=0.85)
        (ecc_cursor,) = heat_ax2.plot([], [], marker="o", color="#A78BFA", markersize=4)
        state_text = fig.text(0.045, 0.935, "", color="#E2E8F0", fontsize=10, family="monospace", va="top")
        fig.suptitle(recipe.title, x=0.045, y=0.965, ha="left", fontsize=15, fontweight="bold")

        def update(frame_ordinal: int) -> list[Any]:
            j = int(frame_indices[int(frame_ordinal)])
            time_now = float(times[j])
            orbit_line.set_data(xy[:j + 1, 0], xy[:j + 1, 1])
            vehicle_dot.set_data([xy[j, 0]], [xy[j, 1]])
            pos_scale = max(max_radius * 0.018, 20.0)
            nose, lift, drag = _project_body_vectors(states, j, x_basis, y_basis)
            center = xy[j]
            side = np.asarray([-nose[1], nose[0]])
            tri = np.asarray([center + nose * pos_scale, center - 0.62 * nose * pos_scale + 0.42 * side * pos_scale,
                              center - 0.62 * nose * pos_scale - 0.42 * side * pos_scale])
            vehicle_shape.set_xy(tri)
            lift_line.set_data([center[0], center[0] + lift[0] * pos_scale * 2.1],
                                [center[1], center[1] + lift[1] * pos_scale * 2.1])
            drag_line.set_data([center[0], center[0] + drag[0] * pos_scale * 1.7],
                                [center[1], center[1] + drag[1] * pos_scale * 1.7])
            if burn[j]:
                nozzle = center - nose * pos_scale
                exhaust = _project_exhaust(states["force_eci_n"][j], nose, x_basis, y_basis)
                tip = nozzle + exhaust * pos_scale * 1.8
                plume_line.set_data([nozzle[0], tip[0]], [nozzle[1], tip[1]])
            else:
                plume_line.set_data([], [])
            alt_cursor.set_data([time_now], [altitude[j]])
            plane_cursor.set_data([time_now], [plane_change[j]])
            heat_cursor.set_data([time_now], [heating[j] / 1000.0])
            ecc_cursor.set_data([time_now], [eccentricity[j]])
            temp_text = "n/a" if not np.isfinite(temperature[j]) else f"{temperature[j] - 273.15:,.0f} °C"
            mass_text = "n/a" if not np.isfinite(mass[j]) else f"{mass[j]:,.2f} kg"
            heat_text = "n/a" if not np.isfinite(heating[j]) else f"{heating[j] / 1000.0:,.2f} kW/m²"
            engine_text = ("ON" if burn[j] else "OFF") if burn_known[j] else "n/a"
            time_value = format_animation_time(time_now, decimal_places=decimal_places, width=time_width)
            state_text.set_text(
                f"t + {time_value} s    ALT {altitude[j]:,.2f} km    Δplane {plane_change[j]:.3f}°    "
                f"e {eccentricity[j]:.6f}    q̇ {heat_text}    "
                f"T {temp_text}    m {mass_text}    ENGINE {engine_text}"
            )
            return [orbit_line, vehicle_dot, vehicle_shape, lift_line, drag_line, plume_line,
                    alt_cursor, plane_cursor, heat_cursor, ecc_cursor, state_text]

        animation_obj = animation.FuncAnimation(fig, update, frames=int(frame_times.size),
                                                 interval=1000.0 / float(spec.fps), blit=False)
        format_limits = {
            (0, "x"): (-max_radius, max_radius), (0, "y"): (-max_radius, max_radius),
            (1, "x"): (float(times[0]), float(times[-1])), (1, "y"): _series_limits(altitude, minimum_span=1.0),
            (2, "x"): (float(times[0]), float(times[-1])), (2, "y"): _series_limits(heating / 1000.0, minimum_span=0.1),
        }
        # Contact-sheet indices refer to encoded frames, not source samples.
        key_frames = set((np.flatnonzero(np.diff(burn[frame_indices])) + 1).tolist())
        key_frames.add(int(np.argmin(altitude[frame_indices])))
        if np.any(np.isfinite(heating[frame_indices])):
            key_frames.add(int(np.nanargmax(heating[frame_indices])))
        key_indices = tuple(sorted(key_frames))
        source = {
            "review_store": _review_store_identity(workspace),
            "evidence_path": str(dict(spec.extra or {}).get("evidence_path", "")),
            "query_sha256": hashlib.sha256(recipe.sql.encode("utf-8")).hexdigest(),
            "recipe_id": recipe.recipe_id,
            "recipe_version": recipe.recipe_version,
            "renderer_id": recipe.renderer_id,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "frame_plan": frame_plan,
            "derived_quantities": ("altitude_km", "eccentricity", "plane_change_deg"),
        }
        policy = animation_quality_policy_for_recipe(recipe.recipe_id)
        try:
            report = save_animation_with_quality(
                animation_obj,
                fig,
                target,
                update=update,
                frame_values=tuple(range(int(frame_times.size))),
                frame_times_s=tuple(float(value) for value in frame_times),
                fps=spec.fps,
                camera_policy=spec.camera_policy,
                metadata=metadata,
                artifact_id=artifact_id,
                style_name=spec.style_name,
                format_limits=format_limits,
                key_frame_indices=key_indices,
                source=source,
                policy=policy,
                logical_contact_sheet_path=logical_contact_sheet,
                logical_quality_receipt_path=logical_quality_receipt,
            )
        finally:
            plt.close(fig)
    artifact = ReviewAnimationArtifact(
        artifact_id=artifact_id,
        path=target,
        relative_path=_relative_to_output(workspace, logical_target),
        contact_sheet_path=target.with_suffix(".contact-sheet.png"),
        quality_receipt_path=target.with_suffix(".quality.json"),
        row_count=result.row_count,
        truncated=result.truncated,
        spec=spec,
        qa=report.to_dict(),
        logical_path=logical_target,
        logical_contact_sheet_path=logical_contact_sheet,
        logical_quality_receipt_path=logical_quality_receipt,
    )
    if record:
        record_generated_animation(workspace, artifact, recipe=recipe,
                                   writer=writer, logical_output_dir=logical_output_dir)
    return artifact


def _finite_series(values: Any, length: int, *, default: float) -> np.ndarray:
    if values is None:
        return np.full(length, default, dtype=float)
    out = np.asarray([default if value is None else value for value in values], dtype=float)
    if out.size != length:
        return np.full(length, default, dtype=float)
    return np.where(np.isfinite(out), out, default)


def _atmospheric_state_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    def arr(name: str, default: Any = np.nan) -> np.ndarray:
        return np.asarray([row.get(name, default) if row.get(name, default) is not None else default for row in rows], dtype=float)

    burn, force = _atmospheric_burn_arrays(rows)

    return {
        "time_s": arr("time_s"),
        "position": np.asarray([[float(row["pos_x_eci_km"]), float(row["pos_y_eci_km"]), float(row["pos_z_eci_km"])] for row in rows]),
        "velocity": np.asarray([[float(row["vel_x_eci_km_s"]), float(row["vel_y_eci_km_s"]), float(row["vel_z_eci_km_s"])] for row in rows]),
        "quaternion": np.column_stack([arr(f"quat_{axis}") for axis in "wxyz"]),
        "heat_rate_w_m2": arr("heat_rate_w_m2"),
        "density_kg_m3": arr("density_kg_m3"),
        "dynamic_pressure_pa": arr("dynamic_pressure_pa"),
        "temperature_k": arr("temperature_k", np.nan),
        "mass_kg": arr("mass_kg", np.nan),
        "burn_active": burn,
        "force_eci_n": force,
        "altitude_km": arr("altitude_km", np.nan),
        "eccentricity": arr("eccentricity", np.nan),
        "plane_change_deg": arr("plane_change_deg", np.nan),
        "lift_eci_n": np.asarray([row.get("lift_eci_n") for row in rows], dtype=object),
        "drag_eci_n": np.asarray([row.get("drag_eci_n") for row in rows], dtype=object),
    }


def _prefer_recorded(values: Any, derived: np.ndarray) -> np.ndarray:
    if values is None:
        return np.asarray(derived, dtype=float)
    recorded = np.asarray(values, dtype=float)
    if recorded.shape != derived.shape:
        return np.asarray(derived, dtype=float)
    valid = np.isfinite(recorded)
    return np.where(valid, recorded, derived)


def _orbital_eccentricity(position: np.ndarray, velocity: np.ndarray) -> float:
    mu = 398600.4418
    h = np.cross(position, velocity)
    return float(np.linalg.norm(np.cross(velocity, h) / mu - position / max(float(np.linalg.norm(position)), 1.0e-12)))


def _series_limits(values: np.ndarray, *, minimum_span: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return -0.5 * minimum_span, 0.5 * minimum_span
    low, high = float(np.min(finite)), float(np.max(finite))
    center = 0.5 * (low + high)
    half = max(0.5 * (high - low) * 1.18, 0.5 * minimum_span)
    return center - half, center + half


def _project_exhaust(
    force: np.ndarray, nose: np.ndarray, x_basis: np.ndarray, y_basis: np.ndarray,
) -> np.ndarray:
    if not np.isfinite(force).all():
        # Keep the body-axis symbol for flag-only review histories.
        return -nose
    return -np.array([force @ x_basis, force @ y_basis]) / max(float(np.linalg.norm(force)), 1.0e-12)


def _project_body_vectors(states: dict[str, np.ndarray], index: int, x_basis: np.ndarray, y_basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sim.utils.quaternion import quaternion_to_dcm_bn

    q = states["quaternion"][index]
    norm = float(np.linalg.norm(q))
    nose_eci = quaternion_to_dcm_bn(q / norm)[0] if np.isfinite(norm) and norm > 1.0e-12 else np.zeros(3)
    # Body axes and inertial velocity cannot supply missing force evidence.
    lift_eci = np.zeros(3)
    drag_eci = np.zeros(3)
    for key, target in (("lift_eci_n", "lift"), ("drag_eci_n", "drag")):
        value = states.get(key)
        if value is not None and index < len(value) and value[index] is not None:
            try:
                vector = np.asarray(value[index], dtype=float).reshape(3)
                if np.all(np.isfinite(vector)) and float(np.linalg.norm(vector)) > 1.0e-12:
                    if target == "lift":
                        lift_eci = vector
                    else:
                        drag_eci = vector
            except (TypeError, ValueError):
                pass

    def project(vector: np.ndarray) -> np.ndarray:
        result = np.asarray([float(vector @ x_basis), float(vector @ y_basis)])
        length = float(np.linalg.norm(result))
        return result / max(length, 1.0e-12)

    return project(nose_eci), project(lift_eci), project(drag_eci)


def record_generated_animation(
    workspace: ReviewWorkspace,
    artifact: ReviewAnimationArtifact,
    *,
    recipe: ReviewAnimationRecipe,
    review_store_identity: dict[str, Any] | None = None,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
) -> None:
    writer = writer or _current_output_writer()
    index_path = workspace.review_dir / "generated_artifacts.json"
    index_relative: Path | None = None
    if writer is not None:
        logical_root = Path(logical_output_dir) if logical_output_dir is not None else Path(writer.logical_root)
        index_relative = _lexical_relative_path(index_path, logical_root)
        if index_relative is None:
            raise ValueError("A protected generated-artifact index must be below the logical output root.")
        try:
            # Keep the merge on the writer-owned inode even if the visible
            # output directory is replaced during the operation.
            writer.file_record(index_relative)
            payload = json.loads(writer.read_bytes(index_relative).decode("utf-8"))
            existing = list(payload.get("artifacts", []) or []) if isinstance(payload, dict) else []
        except FileNotFoundError:
            existing = []
        except Exception:
            existing = []
    else:
        if index_path.is_file():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            existing = list(payload.get("artifacts", []) or []) if isinstance(payload, dict) else []
        else:
            existing = []
    existing.append(
        {
            "artifact_id": artifact.artifact_id,
            "artifact_type": "animation",
            "path": artifact.relative_path,
            "contact_sheet_path": _relative_to_output(
                workspace,
                artifact.logical_contact_sheet_path or artifact.contact_sheet_path,
            ),
            "quality_receipt_path": _relative_to_output(
                workspace,
                artifact.logical_quality_receipt_path or artifact.quality_receipt_path,
            ),
            "created_utc": os.environ.get("OEL_GENERATED_UTC", "").strip()
            or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "source": str(dict(artifact.spec.extra or {}).get("source", "oel_review_animation_api")),
            "source_query": recipe.sql,
            "query_sha256": hashlib.sha256(recipe.sql.encode("utf-8")).hexdigest(),
            "review_store": review_store_identity or _review_store_identity(workspace),
            "recipe_id": recipe.recipe_id,
            "recipe_version": recipe.recipe_version,
            "renderer_id": recipe.renderer_id,
            "style_name": artifact.spec.style_name,
            "file_format": artifact.spec.file_format,
            "fps": artifact.spec.fps,
            "camera_policy": artifact.spec.camera_policy,
            "row_count": artifact.row_count,
            "truncated": artifact.truncated,
            "qa": dict(artifact.qa),
            "spec": asdict(artifact.spec),
        }
    )
    encoded = (json.dumps({"artifacts": existing}, indent=2) + "\n").encode("utf-8")
    if writer is None:
        index_path.write_bytes(encoded)
    else:
        assert index_relative is not None
        try:
            writer.write_bytes(index_relative, encoded)
        except FileExistsError:
            writer.update_existing_bytes(index_relative, encoded)


def _group_ric_evidence(result: ReviewQueryResult) -> dict[str, np.ndarray]:
    grouped: dict[str, list[tuple[float, float, float, float]]] = {}
    for row in result.rows:
        sample = _finite_ric_sample(row)
        if sample is None:
            continue
        label = _relative_pair_label(row, str(row.get("pair_id") or "relative trajectory"))
        grouped.setdefault(label, []).append(sample)
    return {
        pair_id: np.asarray(sorted(rows, key=lambda row: row[0]), dtype=float)
        for pair_id, rows in sorted(grouped.items())
        if rows
    }


def _camera_plan(
    grouped: dict[str, np.ndarray],
    frame_times: np.ndarray,
    *,
    planes: tuple[tuple[int, int, str, str, str], ...],
    camera_policy: str,
) -> dict[str, Any]:
    if camera_policy == "follow" and len(frame_times) and planes:
        # Batching changes the order and count of floating-point diagnostics.
        # Trap them locally and replay the original per-plane, per-frame
        # operations under the caller's policy if any arithmetic is exceptional.
        try:
            with np.errstate(all="raise"):
                return _follow_camera_plan(grouped, frame_times, planes)
        except FloatingPointError:
            pass

    all_points = np.concatenate([values[:, 1:4] for values in grouped.values()], axis=0)
    format_limits: list[tuple[tuple[float, float], tuple[float, float]]] = []
    limits_by_plane: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
    for x_index, y_index, _title, _x_label, _y_label in planes:
        x_values = all_points[:, x_index]
        y_values = all_points[:, y_index]
        if camera_policy == "fixed":
            extent = max(float(np.max(np.abs(x_values))), float(np.max(np.abs(y_values))), 0.5) * 1.12
            base_x = (-extent, extent)
            base_y = (-extent, extent)
        else:
            base_x = _padded_limits(x_values)
            base_y = _padded_limits(y_values)
        format_limits.append((base_x, base_y))
        if camera_policy != "follow":
            limits_by_plane.append([(base_x, base_y) for _ in frame_times])
            continue

        current_by_frame: list[np.ndarray] = []
        for time_now in frame_times:
            points: list[tuple[float, float]] = []
            for pair in grouped.values():
                index = int(np.searchsorted(pair[:, 0], time_now, side="right")) - 1
                if index < 0:
                    # The renderer hides this pair until its first sample.
                    continue
                points.append((float(pair[index, 1 + x_index]), float(pair[index, 1 + y_index])))
            current_by_frame.append(np.asarray(points, dtype=float))
        x_span = max((float(np.ptp(points[:, 0])) for points in current_by_frame), default=0.0)
        y_span = max((float(np.ptp(points[:, 1])) for points in current_by_frame), default=0.0)
        x_span = max(x_span * 1.24, 1.0)
        y_span = max(y_span * 1.24, 1.0)
        format_limits[-1] = ((-0.5 * x_span, 0.5 * x_span), (-0.5 * y_span, 0.5 * y_span))
        dynamic: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for points in current_by_frame:
            # Center the fixed span on the extent, since a cluster of markers
            # can pull the mean far enough to clip an outlying marker.
            minimum = np.min(points, axis=0)
            maximum = np.max(points, axis=0)
            center_x, center_y = minimum + 0.5 * (maximum - minimum)
            dynamic.append(
                (
                    (center_x - 0.5 * x_span, center_x + 0.5 * x_span),
                    (center_y - 0.5 * y_span, center_y + 0.5 * y_span),
                )
            )
        limits_by_plane.append(dynamic)
    return {"format_limits": format_limits, "limits": limits_by_plane}


def _follow_camera_plan(
    grouped: dict[str, np.ndarray],
    frame_times: np.ndarray,
    planes: tuple[tuple[int, int, str, str, str], ...],
) -> dict[str, Any]:
    # Each frame comes from at least one finite sample. Accumulate the
    # visible RIC extrema once for all projections, one pair at a time.
    minimum = np.full((len(frame_times), 3), np.inf)
    maximum = np.full_like(minimum, -np.inf)
    for pair in grouped.values():
        indices = np.searchsorted(pair[:, 0], frame_times, side="right") - 1
        visible = indices >= 0
        points = pair[indices[visible], 1:4]
        minimum[visible] = np.minimum(minimum[visible], points)
        maximum[visible] = np.maximum(maximum[visible], points)

    # A fixed span centered on the extent keeps outlying markers visible.
    ranges = maximum - minimum
    centers = minimum + 0.5 * ranges
    half_span = [0.5 * max(float(span) * 1.24, 1.0) for span in np.max(ranges, axis=0)]
    lower = centers - half_span
    upper = centers + half_span
    format_limits = []
    limits_by_plane = []
    for x, y, _title, _x_label, _y_label in planes:
        dx, dy = half_span[x], half_span[y]
        format_limits.append(((-dx, dx), (-dy, dy)))
        limits_by_plane.append([
            ((lo[x], hi[x]), (lo[y], hi[y])) for lo, hi in zip(lower, upper, strict=True)
        ])
    return {"format_limits": format_limits, "limits": limits_by_plane}


def _padded_limits(values: np.ndarray, *, minimum_span: float = 1.0, margin: float = 0.12) -> tuple[float, float]:
    lower = float(np.min(values))
    upper = float(np.max(values))
    center = 0.5 * (lower + upper)
    span = max(upper - lower, minimum_span)
    half = 0.5 * span * (1.0 + 2.0 * margin)
    return center - half, center + half


def _extrema_frame_indices(grouped: dict[str, np.ndarray], frame_times: np.ndarray) -> tuple[int, ...]:
    rows = np.concatenate([values for values in grouped.values()], axis=0)
    magnitude = np.linalg.norm(rows[:, 1:4], axis=1)
    extrema_times = (float(rows[int(np.argmin(magnitude)), 0]), float(rows[int(np.argmax(magnitude)), 0]))
    return tuple(int(np.argmin(np.abs(frame_times - value))) for value in extrema_times)


def _scenario_name(workspace: ReviewWorkspace) -> str:
    try:
        result = workspace.query("SELECT scenario_name FROM run_metadata LIMIT 1", max_rows=1)
        if result.rows:
            value = str(result.rows[0].get("scenario_name") or "").strip()
            if value:
                return value
    except Exception:
        pass
    return workspace.output_dir.name


def _review_store_identity(workspace: ReviewWorkspace) -> dict[str, Any]:
    return workspace.evidence_identity()


def _relative_to_output(workspace: ReviewWorkspace, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(workspace.output_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _current_output_writer() -> Any | None:
    try:
        from sim.security.output_writes import current_output_writer
    except ImportError:
        return None
    return current_output_writer()


__all__ = ["ReviewAnimationArtifact", "record_generated_animation", "render_review_animation_artifact"]

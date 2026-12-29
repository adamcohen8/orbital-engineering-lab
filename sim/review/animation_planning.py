"""Content-bound planning for agent-native review animations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from sim.plotting.animation_quality import (
    animation_quality_policy_for_recipe,
    select_bounded_animation_frames,
    validate_animation_encoding_fps,
)
from sim.review.animation_recipes import ReviewAnimationRecipe, get_review_animation_recipe
from sim.review.generated_artifacts import assert_review_render_source, staged_review_render
from sim.review.plotting import _logical_artifact_path
from sim.review.workspace import ReviewQueryResult, ReviewWorkspace
from sim.utils.figure_size import cap_figsize
from sim.utils.io import read_regular_file_nofollow

REVIEW_ANIMATION_PLAN_SCHEMA_VERSION = 1
# Portable study exports are larger than a review manifest but remain bounded
# so the evidence-path route cannot turn the animation tool into an unbounded
# file reader.
MAX_ATMOSPHERIC_PASS_EVIDENCE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _PortableAnimationWorkspace:
    """Minimal evidence identity used by the standalone JSON route."""

    output_dir: Path
    evidence_path: Path
    evidence_sha256: str
    size_bytes: int

    @property
    def review_dir(self) -> Path:
        return self.output_dir

    def freeze_source(self) -> None:
        return None

    def evidence_identity(self) -> dict[str, Any]:
        return {
            "relative_path": str(self.evidence_path),
            "sha256": self.evidence_sha256,
            "size_bytes": self.size_bytes,
            "source_kind": "portable_atmospheric_pass_json",
        }


@dataclass(frozen=True)
class ReviewAnimationSpec:
    recipe_id: str
    artifact_id: str
    style_name: str = "oel_dark"
    file_format: str = "mp4"
    fps: float = 20.0
    frame_stride: int = 1
    camera_policy: str = "fit_history"
    max_rows: int = 5000
    dpi: int = 120
    extra: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if get_review_animation_recipe(self.recipe_id) is None:
            raise ValueError(f"Unknown supported review animation recipe '{self.recipe_id}'.")
        if self.style_name not in {"oel_dark", "oel_light"}:
            raise ValueError("Review animation style must be 'oel_dark' or 'oel_light'.")
        if self.file_format not in {"mp4", "gif"}:
            raise ValueError("Review animation format must be 'mp4' or 'gif'.")
        if not 1.0 <= float(self.fps) <= 60.0:
            raise ValueError("Review animation fps must be between 1 and 60.")
        validate_animation_encoding_fps(self.file_format, float(self.fps))
        if not 1 <= int(self.frame_stride) <= 1000:
            raise ValueError("Review animation frame_stride must be between 1 and 1000.")
        if self.camera_policy not in {"fixed", "fit_history", "follow"}:
            raise ValueError("Review animation camera_policy must be 'fixed', 'fit_history', or 'follow'.")
        max_allowed_rows = 100_000 if self.recipe_id == "atmospheric_pass_3d" else 5000
        if not 1 <= int(self.max_rows) <= max_allowed_rows:
            raise ValueError(f"Review animation max_rows must be between 1 and {max_allowed_rows}.")
        if not 72 <= int(self.dpi) <= 200:
            raise ValueError("Review animation dpi must be between 72 and 200.")


def animation_spec_from_mapping(arguments: Mapping[str, Any], *, source: str) -> ReviewAnimationSpec:
    return ReviewAnimationSpec(
        recipe_id=str(arguments["recipe_id"]),
        artifact_id=str(arguments["artifact_id"]),
        style_name=str(arguments.get("style", "oel_dark") or "oel_dark"),
        file_format=str(arguments.get("format", "mp4") or "mp4"),
        fps=float(arguments.get("fps", 20.0)),
        frame_stride=int(arguments.get("frame_stride", 1)),
        camera_policy=str(arguments.get("camera_policy", "fit_history") or "fit_history"),
        max_rows=int(arguments.get("max_rows", 5000)),
        dpi=int(arguments.get("dpi", 120)),
        extra={
            "source": source,
            "animation_contract": "typed_review_animation_v1",
            **({"evidence_path": str(arguments["evidence_path"])} if arguments.get("evidence_path") else {}),
        },
    )


def _encoded_pixels(inches: float, spec: ReviewAnimationSpec) -> int:
    # Matplotlib truncates fractional canvas pixels. The MP4 writer pads
    # the right and bottom edges for 4:2:0 chroma subsampling.
    pixels = int(inches * spec.dpi)
    return pixels + pixels % 2 if spec.file_format == "mp4" else pixels


def plan_review_animation(
    output_dir: str | Path,
    spec: ReviewAnimationSpec,
    *,
    protected: bool | None = None,
) -> dict[str, Any]:
    external_path = str(dict(spec.extra or {}).get("evidence_path", "") or "").strip()
    if external_path:
        if spec.recipe_id != "atmospheric_pass_3d":
            raise ValueError("evidence_path is supported only by the atmospheric_pass_3d recipe.")
        planned = plan_portable_atmospheric_pass(external_path, spec)
        planned["output_dir"] = str(Path(output_dir).expanduser().resolve())
        return planned
    with (
        ReviewWorkspace.open(output_dir)
        if protected is None
        else ReviewWorkspace.open(output_dir, protected=protected)
    ) as workspace:
        workspace.freeze_source()
        identity = workspace.evidence_identity()
        recipe, result = load_review_animation_evidence(workspace, spec)
        frame_plan = review_animation_frame_plan(result, spec)
        policy = animation_quality_policy_for_recipe(recipe.recipe_id)
        assert_review_render_source(workspace, phase="animation was being planned")
        plan_id = _review_animation_plan_id_from_evidence(
            workspace, spec, recipe, result, review_store_identity=identity
        )
        warnings: list[str] = []
        if result.truncated:
            warnings.append("The review query reached max_rows; rendering is blocked because the movie would omit evidence.")
        if frame_plan["render_frame_count"] < 2:
            warnings.append("Rendering requires complete evidence at two distinct times.")
        if spec.recipe_id == "atmospheric_pass_3d":
            warnings.extend(_burn_sampling_warnings(result, frame_plan))
        if frame_plan["effective_frame_stride"] > spec.frame_stride:
            warnings.append(
                "The frame stride was increased deterministically to satisfy the animation frame and duration limits."
            )
        return {
            "status": "planned",
            "output_dir": str(workspace.output_dir),
            "review_store": identity["relative_path"],
            "animation_plan_id": plan_id,
            "spec": asdict(spec),
            "recipe": recipe.to_dict(),
            "row_count": result.row_count,
            "truncated": result.truncated,
            "source_frame_count": frame_plan["source_frame_count"],
            "render_frame_count": frame_plan["render_frame_count"],
            "effective_frame_stride": frame_plan["effective_frame_stride"],
            "encoded_duration_s": frame_plan["encoded_duration_s"],
            "resource_estimate": {
                "width_px": _encoded_pixels(15.0, spec),
                "height_px": _encoded_pixels(cap_figsize(15.0, 7.8 if recipe.recipe_id == "atmospheric_pass_3d" else 4.8)[1], spec),
                "maximum_file_bytes": policy.max_file_bytes,
                "maximum_frames": policy.max_frames,
                "maximum_duration_s": policy.max_duration_s,
            },
            "warnings": warnings,
            "render_ready": not result.truncated and frame_plan["render_frame_count"] >= 2,
            "render_authorized": False,
            "visual_review_required": True,
        }


def plan_portable_atmospheric_pass(
    evidence_path: str | Path,
    spec: ReviewAnimationSpec,
) -> dict[str, Any]:
    """Plan an atmospheric-pass animation directly from portable JSON evidence."""

    if spec.recipe_id != "atmospheric_pass_3d":
        raise ValueError("Portable evidence planning requires the atmospheric_pass_3d recipe.")
    path = Path(evidence_path).expanduser().resolve()
    workspace, result = _load_portable_animation(path, max_rows=spec.max_rows)
    recipe = get_review_animation_recipe(spec.recipe_id)
    assert recipe is not None
    frame_plan = review_animation_frame_plan(result, spec)
    plan_id = _review_animation_plan_id_from_evidence(
        workspace, spec, recipe, result, review_store_identity=workspace.evidence_identity()
    )
    policy = animation_quality_policy_for_recipe(recipe.recipe_id)
    mesh = _mesh_requested(spec)
    if mesh:
        import numpy as np

        from sim.review.entry_film import _load_product, _time_map

        product, digest = _load_product(path)
        if workspace.evidence_identity()["sha256"] != digest:
            raise ValueError("Evidence changed during planning.")
        times = np.asarray([r["time_s"] for r in product["samples"]], dtype=float)
        physical, film = _time_map(times, product, 60.)
        if np.any(np.diff(film) < 60 / (int(spec.fps)*60-1)):
            raise ValueError("Insufficient frames to show every event.")
        frame_plan.update(render_frame_count=int(spec.fps)*60, encoded_duration_s=60., effective_frame_stride=None)
    return {
        "status": "planned",
        "output_dir": str(path.parent),
        "review_store": str(path),
        "evidence_path": str(path),
        "evidence_sha256": workspace.evidence_identity()["sha256"],
        **({"time_map_physical_s":physical.tolist(),"time_map_film_s":film.tolist()} if mesh else {}),
        "animation_plan_id": plan_id,
        "spec": asdict(spec),
        "recipe": {**recipe.to_dict(), **({"renderer_id":"entry_film_3d"} if mesh else {})},
        "row_count": result.row_count,
        "truncated": result.truncated,
        "source_frame_count": frame_plan["source_frame_count"],
        "render_frame_count": frame_plan["render_frame_count"],
        "effective_frame_stride": frame_plan["effective_frame_stride"],
        "encoded_duration_s": frame_plan["encoded_duration_s"],
        "resource_estimate": {
            "width_px": 1280 if mesh else _encoded_pixels(15.0, spec),
            "height_px": 720 if mesh else _encoded_pixels(cap_figsize(15.0, 7.8)[1], spec),
            "maximum_file_bytes": policy.max_file_bytes,
            "maximum_frames": policy.max_frames,
            "maximum_duration_s": policy.max_duration_s,
        },
        "warnings": [] if mesh else _burn_sampling_warnings(result, frame_plan),
        "render_ready": not result.truncated and frame_plan["render_frame_count"] >= 2,
        "render_authorized": False,
        "visual_review_required": True,
    }


def _mesh_requested(spec: ReviewAnimationSpec) -> bool:
    if (spec.extra or {}).get("renderer") != "entry_film_3d":
        return False
    if spec.file_format != "mp4" or int(spec.fps) != spec.fps or spec.fps > 30 or spec.frame_stride != 1:
        raise ValueError("The portable 3-D film requires MP4, integer fps up to 30 and unit stride.")
    return True


def render_portable_atmospheric_pass(
    evidence_path: str | Path,
    spec: ReviewAnimationSpec,
    *,
    animation_plan_id: str,
    path: str | Path,
    texture_path: str | Path | None = None,
    comparison: str | Path | None = None,
) -> Any:
    """Render a content-bound atmospheric-pass movie from portable JSON evidence."""

    if spec.recipe_id != "atmospheric_pass_3d":
        raise ValueError("Portable evidence rendering requires the atmospheric_pass_3d recipe.")
    evidence = Path(evidence_path).expanduser().resolve()
    workspace, result = _load_portable_animation(evidence, max_rows=spec.max_rows)
    recipe = get_review_animation_recipe(spec.recipe_id)
    assert recipe is not None
    identity = workspace.evidence_identity()
    current_id = _review_animation_plan_id_from_evidence(
        workspace, spec, recipe, result, review_store_identity=identity
    )
    if str(animation_plan_id) != current_id:
        raise ValueError("The portable atmospheric-pass animation plan is stale.")
    from sim.review.animation_rendering import _render_atmospheric_pass_artifact

    target = Path(path).expanduser().resolve()
    _check_animation_suffix(target, spec)
    target.parent.mkdir(parents=True, exist_ok=True)
    if _mesh_requested(spec):
        from sim.review.entry_film import render_entry_film

        extra = spec.extra or {}
        for key, source in (("texture_sha256",texture_path),("comparison_sha256",comparison)):
            digest = hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None
            if digest != extra.get(key):
                raise ValueError("Companion input differs from the approved plan.")
        return render_entry_film(evidence, target, fps=int(spec.fps), texture_path=texture_path,
                                 comparison=comparison, title=extra.get("title","Atmospheric steering"),
                                 expected_sha256=identity["sha256"], plan_id=current_id)
    return _render_atmospheric_pass_artifact(
        workspace, recipe, result, spec,
        target=target, logical_target=target,
        logical_contact_sheet=target.with_suffix(".contact-sheet.png"),
        logical_quality_receipt=target.with_suffix(".quality.json"),
        writer=None, logical_output_dir=target.parent, record=False,
    )


def _check_animation_suffix(target: Path, spec: ReviewAnimationSpec) -> None:
    if target.suffix.lower() != f".{spec.file_format}":
        raise ValueError(f"Expected an {spec.file_format.upper()} output path for the planned animation.")


def render_review_animation(
    output_dir: str | Path,
    spec: ReviewAnimationSpec,
    *,
    animation_plan_id: str,
    path: str | Path,
    record: bool = True,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
    protected: bool | None = None,
) -> Any:
    if _mesh_requested(spec):
        # The general route returns ReviewAnimationArtifact and lacks the
        # mesh renderer's texture and comparison inputs.
        raise ValueError("Use render_portable_atmospheric_pass for an entry_film_3d plan.")
    external_path = str(dict(spec.extra or {}).get("evidence_path", "") or "").strip()
    if external_path:
        if spec.recipe_id != "atmospheric_pass_3d":
            raise ValueError("evidence_path is supported only by the atmospheric_pass_3d recipe.")
        if record:
            raise ValueError(
                "Portable atmospheric-pass rendering cannot record into a review store; use record=False."
            )
        evidence = Path(external_path).expanduser().resolve()
        workspace, result = _load_portable_animation(
            evidence, max_rows=spec.max_rows, output_dir=Path(output_dir).expanduser().resolve(),
        )
        recipe = get_review_animation_recipe(spec.recipe_id)
        assert recipe is not None
        identity = workspace.evidence_identity()
        current_id = _review_animation_plan_id_from_evidence(
            workspace, spec, recipe, result, review_store_identity=identity
        )
        if str(animation_plan_id) != current_id:
            raise ValueError("The portable atmospheric-pass animation plan is stale.")
        from sim.review.animation_rendering import render_review_animation_artifact

        target = Path(path)
        _check_animation_suffix(target, spec)
        logical_target = _logical_artifact_path(target, writer=writer, logical_output_dir=logical_output_dir)
        with staged_review_render(
            target, writer=writer, companions=(".contact-sheet.png", ".quality.json")
        ) as staged:
            artifact = render_review_animation_artifact(
                workspace,
                recipe,
                result,
                spec,
                path=staged,
                record=False,
                logical_output_dir=logical_target.parent,
                _staging_call=True,
            )
        return replace(
            artifact,
            path=target,
            contact_sheet_path=target.with_suffix(".contact-sheet.png"),
            quality_receipt_path=target.with_suffix(".quality.json"),
        )
    with (
        ReviewWorkspace.open(output_dir)
        if protected is None
        else ReviewWorkspace.open(output_dir, protected=protected)
    ) as workspace:
        workspace.freeze_source()
        identity = workspace.evidence_identity()
        recipe, result = load_review_animation_evidence(workspace, spec)
        current_id = _review_animation_plan_id_from_evidence(
            workspace, spec, recipe, result, review_store_identity=identity
        )
        if str(animation_plan_id) != current_id:
            raise ValueError(
                "The animation_plan_id is stale or does not match the review store and animation specification."
            )
        if result.truncated:
            raise ValueError(
                "The review animation query is truncated; increase max_rows within its allowed limit or use a smaller study."
            )
        from sim.review.animation_rendering import (
            record_generated_animation,
            render_review_animation_artifact,
        )

        target = Path(path)
        _check_animation_suffix(target, spec)
        logical_target = _logical_artifact_path(target, writer=writer, logical_output_dir=logical_output_dir)
        with staged_review_render(
            target, writer=writer, companions=(".contact-sheet.png", ".quality.json")
        ) as staged:
            artifact = render_review_animation_artifact(
                workspace,
                recipe,
                result,
                spec,
                path=staged,
                record=False,
                logical_output_dir=logical_target.parent,
                _staging_call=True,
            )
            assert_review_render_source(workspace, phase="planned animation was rendering")
        artifact = replace(
            artifact,
            path=target,
            contact_sheet_path=target.with_suffix(".contact-sheet.png"),
            quality_receipt_path=target.with_suffix(".quality.json"),
        )
        if record:
            record_generated_animation(
                workspace,
                artifact,
                recipe=recipe,
                review_store_identity=identity,
                writer=writer,
                logical_output_dir=logical_output_dir,
            )
        return artifact


def review_animation_plan_id(workspace: ReviewWorkspace, spec: ReviewAnimationSpec) -> str:
    external_path = str((spec.extra or {}).get("evidence_path", "") or "").strip()
    if external_path:
        return plan_portable_atmospheric_pass(external_path, spec)["animation_plan_id"]
    workspace.freeze_source()
    recipe, result = load_review_animation_evidence(workspace, spec)
    assert_review_render_source(workspace, phase="animation was being planned")
    return _review_animation_plan_id_from_evidence(workspace, spec, recipe, result)


def _review_animation_plan_id_from_evidence(
    workspace: ReviewWorkspace,
    spec: ReviewAnimationSpec,
    recipe: ReviewAnimationRecipe,
    result: ReviewQueryResult,
    *,
    review_store_identity: dict[str, Any] | None = None,
) -> str:
    payload = {
        "schema_version": REVIEW_ANIMATION_PLAN_SCHEMA_VERSION,
        "animation_quality_policy": {
            "policy_id": animation_quality_policy_for_recipe(recipe.recipe_id).policy_id,
            "version": animation_quality_policy_for_recipe(recipe.recipe_id).version,
        },
        "review_store": review_store_identity or workspace.evidence_identity(),
        "recipe": recipe.to_dict(),
        "spec": asdict(spec),
        "frame_plan": review_animation_frame_plan(result, spec),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "oel-review-animation-plan-v1:" + hashlib.sha256(encoded).hexdigest()


def load_review_animation_evidence(
    workspace: ReviewWorkspace,
    spec: ReviewAnimationSpec,
) -> tuple[ReviewAnimationRecipe, ReviewQueryResult]:
    recipe = get_review_animation_recipe(spec.recipe_id)
    if recipe is None:
        raise ValueError(f"Unknown supported review animation recipe '{spec.recipe_id}'.")
    external_path = str(dict(spec.extra or {}).get("evidence_path", "") or "").strip()
    if external_path:
        if recipe.recipe_id != "atmospheric_pass_3d":
            raise ValueError("evidence_path is supported only by the atmospheric_pass_3d recipe.")
        return recipe, _load_atmospheric_evidence_file(external_path, max_rows=spec.max_rows)
    if recipe.recipe_id == "atmospheric_pass_3d":
        missing_tables = sorted(set(recipe.supported_tables) - set(workspace.tables()))
        if missing_tables:
            raise ValueError("Review animation requires missing tables: " + ", ".join(missing_tables))
        return recipe, _load_atmospheric_review_evidence(workspace, max_rows=spec.max_rows)
    missing_tables = sorted(set(recipe.supported_tables) - set(workspace.tables()))
    if missing_tables:
        raise ValueError("Review animation requires missing tables: " + ", ".join(missing_tables))
    result = workspace.query(recipe.sql, max_rows=spec.max_rows)
    if result.row_count == 0:
        raise ValueError("Review animation query returned no evidence rows.")
    missing_columns = sorted(set(recipe.required_columns) - set(result.columns))
    if missing_columns:
        raise ValueError("Review animation query is missing columns: " + ", ".join(missing_columns))
    return recipe, result


def _load_atmospheric_review_evidence(workspace: ReviewWorkspace, *, max_rows: int) -> ReviewQueryResult:
    """Read base states and sparse diagnostics in separate bounded queries.

    A single pivoted join multiplies every state by each heating metric and is
    needlessly expensive for a long orbit. The separate queries preserve the
    same read-only evidence contract while keeping the VM-step budget bounded.
    """

    state_result = workspace.query(
        "SELECT sample_index, time_s, object_id, pos_x_eci_km, pos_y_eci_km, pos_z_eci_km, "
        "vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s, quat_w, quat_x, quat_y, quat_z, mass_kg "
        "FROM object_state WHERE object_id IS NOT NULL ORDER BY object_id, time_s, sample_index",
        max_rows=max_rows,
        max_vm_steps=2_000_000,
        max_result_bytes=None,
    )
    if state_result.truncated:
        return ReviewQueryResult(columns=state_result.columns, rows=state_result.rows,
                                 row_count=state_result.row_count, truncated=True)
    rows = [dict(row) for row in state_result.rows]
    by_key = {(str(row["object_id"]), int(row["sample_index"])): row for row in rows}
    heat_result = workspace.query(
        "SELECT sample_index, object_id, metric_name, value FROM aerodynamic_heating "
        "WHERE metric_name IN ('density_kg_m3','relative_speed_m_s','dynamic_pressure_pa','heat_rate_w_m2','heat_load_j_m2') "
        "ORDER BY object_id, sample_index, metric_name",
        max_rows=max(5 * max_rows, 1000), max_vm_steps=2_000_000, max_result_bytes=None,
    )
    for item in heat_result.rows:
        row = by_key.get((str(item["object_id"]), int(item["sample_index"])))
        if row is not None:
            row[str(item["metric_name"])] = item.get("value")
    thrust_result = workspace.query(
        "SELECT sample_index, object_id, MAX(CASE WHEN accel_norm_km_s2 IS NOT NULL THEN burn_active END) AS burn_active, "
        "MAX(accel_norm_km_s2) AS thrust_accel_km_s2 FROM thrust "
        "GROUP BY sample_index, object_id ORDER BY object_id, sample_index",
        max_rows=max_rows, max_vm_steps=2_000_000, max_result_bytes=None,
    )
    for item in thrust_result.rows:
        row = by_key.get((str(item["object_id"]), int(item["sample_index"])))
        if row is not None:
            row["burn_active"] = item.get("burn_active")
            row["thrust_accel_km_s2"] = item.get("thrust_accel_km_s2")
    columns = list(rows[0]) if rows else list(state_result.columns)
    return ReviewQueryResult(columns=columns, rows=rows, row_count=len(rows),
                             truncated=heat_result.truncated or thrust_result.truncated)


def _atmospheric_burn_arrays(rows: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Resolve engine state consistently for sample selection and display."""
    import numpy as np

    # The portable aero mission records delivered thrust at interval starts,
    # without a burn flag. Match entry_film's threshold and retain unknowns.
    burn = np.asarray([row.get("burn_active") for row in rows], dtype=float)
    force = np.full((len(rows), 3), np.nan)
    for i, row in enumerate(rows):
        value = row.get("force_eci_n")
        if value is None:
            continue
        try:
            vector = np.asarray(value, dtype=float)
        except (TypeError, ValueError, OverflowError):
            continue
        if vector.shape == (3,) and np.isfinite(vector).all():
            force[i] = vector
            if not np.isfinite(burn[i]):
                burn[i] = np.linalg.norm(vector) > 1.0e-9

    return burn, force


def _burn_sampling_warnings(result: ReviewQueryResult, frame_plan: dict[str, Any]) -> list[str]:
    """Flag recorded engine-on intervals missed entirely by the strided renderer."""
    if frame_plan["render_frame_count"] == frame_plan["source_frame_count"]:
        return []
    rows = sorted(
        (row for row in result.rows if _finite_atmospheric_sample(row) is not None),
        key=lambda row: float(row["time_s"]),
    )
    burn, _ = _atmospheric_burn_arrays(rows)
    selected = set(frame_plan["source_frame_indices"])
    in_burn = visible = False
    for index, value in enumerate(burn):
        if value > 0.5:
            in_burn = True
            visible = visible or index in selected
        elif in_burn:
            if not visible:
                return ["Frame sampling omits an entire recorded burn from the engine display."]
            in_burn = visible = False
    # The final sample is always selected.
    return []


def review_animation_frame_plan(result: ReviewQueryResult, spec: ReviewAnimationSpec) -> dict[str, Any]:
    policy = animation_quality_policy_for_recipe(spec.recipe_id)
    if spec.recipe_id == "atmospheric_pass_3d":
        times = []
        objects = set()
        for row in result.rows:
            sample = _finite_atmospheric_sample(row)
            if sample is not None:
                times.append(sample[0])
                objects.add(str(row.get("object_id") or "spacecraft"))
        if not times:
            raise ValueError("Atmospheric-pass evidence contains no complete finite ECI states.")
        if len(objects) != 1:
            raise ValueError("Atmospheric-pass animation supports exactly one object per evidence product.")
        if len(times) != len(set(times)):
            raise ValueError("Atmospheric-pass states must have distinct sample times.")
        times.sort()
    else:
        times = sorted({sample[0] for row in result.rows if (sample := _finite_ric_sample(row)) is not None})
        if not times:
            raise ValueError("Review animation evidence contains no complete finite rectangular RIC samples.")
    selected, effective_stride = select_bounded_animation_frames(
        len(times), fps=float(spec.fps), frame_stride=int(spec.frame_stride), policy=policy
    )
    return {
        "source_frame_count": len(times),
        "render_frame_count": len(selected),
        "effective_frame_stride": effective_stride,
        "source_frame_indices": list(selected),
        "frame_times_s": [times[index] for index in selected],
        "encoded_duration_s": len(selected) / float(spec.fps),
    }


def _finite_ric_sample(row: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    try:
        sample = (
            float(row["time_s"]),
            float(row["r_radial_km"]),
            float(row["i_intrack_km"]),
            float(row["c_crosstrack_km"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (
        math.isfinite(sample[0])
        and math.isfinite(sample[1])
        and math.isfinite(sample[2])
        and math.isfinite(sample[3])
    ):
        return None
    return sample


def _finite_atmospheric_sample(row: Mapping[str, Any]) -> tuple[float, ...] | None:
    """Validate the portable atmospheric-pass state columns."""

    try:
        sample = (
            float(row["time_s"]),
            float(row["pos_x_eci_km"]),
            float(row["pos_y_eci_km"]),
            float(row["pos_z_eci_km"]),
            float(row["vel_x_eci_km_s"]),
            float(row["vel_y_eci_km_s"]),
            float(row["vel_z_eci_km_s"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return sample if all(math.isfinite(value) for value in sample) else None


def _load_atmospheric_evidence_file(path_text: str, *, max_rows: int) -> ReviewQueryResult:
    """Load a bounded, portable atmospheric-pass evidence JSON document."""

    return _load_portable_animation(Path(path_text).expanduser(), max_rows=max_rows)[1]


def _load_portable_animation(
    path: Path, *, max_rows: int, output_dir: Path | None = None,
) -> tuple[_PortableAnimationWorkspace, ReviewQueryResult]:
    """Bind planning and rendering to the same bytes as the parsed rows."""

    if not path.is_file():
        raise ValueError(f"Atmospheric-pass evidence file does not exist: {path}")
    if path.stat().st_size > MAX_ATMOSPHERIC_PASS_EVIDENCE_BYTES:
        raise ValueError("Atmospheric-pass evidence file exceeds the 64 MiB limit.")
    try:
        encoded = read_regular_file_nofollow(path, max_bytes=MAX_ATMOSPHERIC_PASS_EVIDENCE_BYTES)
        workspace = _PortableAnimationWorkspace(
            output_dir or path.parent, path, hashlib.sha256(encoded).hexdigest(), len(encoded),
        )
        payload = json.loads(encoded.decode("utf-8"))
        del encoded
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read atmospheric-pass evidence JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Atmospheric-pass evidence must be a JSON object.")
    schema_version = str(payload.get("schema_version", "") or "").strip()
    # The first private aero-study exporter predates the portable schema and
    # emits config/summary/samples. Preserve a bounded read-only migration for
    # those retained studies while requiring the version on new products.
    if not schema_version and isinstance(payload.get("config"), Mapping) and isinstance(payload.get("summary"), Mapping):
        schema_version = "oel.atmospheric_pass.legacy.v0"
    if schema_version not in {"oel.atmospheric_pass.v1", "oel.atmospheric_pass.legacy.v0"}:
        raise ValueError("Atmospheric-pass evidence must declare schema_version 'oel.atmospheric_pass.v1'.")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Atmospheric-pass evidence must contain a non-empty samples array.")
    if len(samples) > int(max_rows):
        raise ValueError("Atmospheric-pass evidence exceeds max_rows; increase the bounded limit explicitly.")
    columns = (
        "sample_index", "time_s", "object_id", "pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km",
        "vel_x_eci_km_s", "vel_y_eci_km_s", "vel_z_eci_km_s", "quat_w", "quat_x", "quat_y", "quat_z",
        "mass_kg", "density_kg_m3", "relative_speed_m_s", "dynamic_pressure_pa", "heat_rate_w_m2",
        "heat_load_j_m2", "burn_active", "thrust_accel_km_s2", "temperature_k", "eccentricity",
        "plane_change_deg",
    )
    rows: list[dict[str, Any]] = []
    previous_time = -math.inf
    for index, raw in enumerate(samples):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Atmospheric-pass sample {index} must be an object.")
        position = raw.get("position_eci_km", raw.get("position"))
        velocity = raw.get("velocity_eci_km_s", raw.get("velocity"))
        quaternion = raw.get("attitude_quat_bn", raw.get("quaternion_bn"))
        if not (isinstance(position, (list, tuple)) and len(position) == 3):
            raise ValueError(f"Atmospheric-pass sample {index} requires position_eci_km[3].")
        if not (isinstance(velocity, (list, tuple)) and len(velocity) == 3):
            raise ValueError(f"Atmospheric-pass sample {index} requires velocity_eci_km_s[3].")
        if quaternion is not None and not (isinstance(quaternion, (list, tuple)) and len(quaternion) == 4):
            raise ValueError(f"Atmospheric-pass sample {index} requires attitude_quat_bn[4].")
        burn_active = raw.get("burn_active")
        if burn_active is not None and burn_active not in (0, 1):
            raise ValueError(f"Atmospheric-pass sample {index} has invalid burn_active.")
        try:
            time_s = float(raw["time_s"])
            values = [float(value) for value in (*position, *velocity, *(quaternion or ()))]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Atmospheric-pass sample {index} contains non-numeric state data.") from exc
        if not math.isfinite(time_s) or time_s <= previous_time or not all(math.isfinite(value) for value in values):
            raise ValueError("Atmospheric-pass samples must have finite, strictly increasing times and states.")
        previous_time = time_s
        if quaternion is None:
            values.extend([None] * 4)
        row = {
            "sample_index": int(raw.get("sample_index", index)), "time_s": time_s,
            "object_id": str(raw.get("object_id", payload.get("object_id", "spacecraft"))),
            "pos_x_eci_km": values[0], "pos_y_eci_km": values[1], "pos_z_eci_km": values[2],
            "vel_x_eci_km_s": values[3], "vel_y_eci_km_s": values[4], "vel_z_eci_km_s": values[5],
            "quat_w": values[6], "quat_x": values[7], "quat_y": values[8], "quat_z": values[9],
            "mass_kg": float(raw["mass_kg"]) if raw.get("mass_kg") is not None else None,
            "density_kg_m3": raw.get("density_kg_m3"), "relative_speed_m_s": raw.get("relative_speed_m_s"),
            "dynamic_pressure_pa": raw.get("dynamic_pressure_pa"), "heat_rate_w_m2": raw.get("heat_rate_w_m2"),
            "heat_load_j_m2": raw.get("heat_load_j_m2"), "burn_active": burn_active,
            "thrust_accel_km_s2": raw.get("thrust_accel_km_s2"), "temperature_k": raw.get("temperature_k"),
            "eccentricity": raw.get("eccentricity"), "plane_change_deg": raw.get("plane_change_deg"),
            "altitude_km": raw.get("altitude_km"), "inclination_deg": raw.get("inclination_deg"),
            "phase": raw.get("phase"), "pass_index": raw.get("pass_index"),
            "alpha_deg": raw.get("alpha_deg"), "bank_deg": raw.get("bank_deg"),
            "pressure_pa": raw.get("pressure_pa"), "load_g": raw.get("load_g"),
            "delta_v_m_s": raw.get("delta_v_m_s"), "mach": raw.get("mach"),
            "lift_eci_n": raw.get("lift_eci_n"), "drag_eci_n": raw.get("drag_eci_n"),
            "force_eci_n": raw.get("force_eci_n"), "surface_rad": raw.get("surface_rad"),
            "dt_s": raw.get("dt_s"),
        }
        temperatures = raw.get("temperatures_k")
        if isinstance(temperatures, Mapping) and temperatures:
            finite_temperatures = [float(value) for value in temperatures.values() if value is not None and math.isfinite(float(value))]
            if finite_temperatures:
                row["temperature_k"] = max(finite_temperatures)
        rows.append(row)
    return workspace, ReviewQueryResult(columns=list(columns), rows=rows, row_count=len(rows), truncated=False)


__all__ = [
    "MAX_ATMOSPHERIC_PASS_EVIDENCE_BYTES",
    "REVIEW_ANIMATION_PLAN_SCHEMA_VERSION",
    "ReviewAnimationSpec",
    "animation_spec_from_mapping",
    "load_review_animation_evidence",
    "plan_review_animation",
    "plan_portable_atmospheric_pass",
    "render_portable_atmospheric_pass",
    "render_review_animation",
    "review_animation_frame_plan",
    "review_animation_plan_id",
]

"""Optical angles-only batch OD receipt adapter."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sim.estimation.optical_recovery_exercise import assess_optical_recovery
from sim.optical_tracking import adapt_optical_ra_dec_observations, validate_optical_angle_packet

from .od_batch_common import (
    load_json,
    make_result,
    merge_defaults,
    nested,
    output_root,
    require_mapping,
    require_sources,
    source_name,
)

METHODS = ("optical_batch",)
_SOURCE_FIELDS = ("observations", "optical", "optical_source", "packet", "source")


def _packet(path: Path, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    raw = load_json(path)
    settings = dict(settings or {})
    if isinstance(raw, list):
        raw = {
            "observations": raw,
            "object_id": str(settings.get("object_id") or "target"),
            "initial_jd_utc": settings.get("initial_jd_utc"),
        }
    if not isinstance(raw, Mapping):
        raise ValueError("optical batch observation source must be a JSON object or row list")
    value = dict(raw)
    if (
        str(value.get("schema_version", "") or "") == "oel.pro_tracking_od_problem.v1"
        or value.get("measurement_model") == "optical_ra_dec"
    ):
        rows = list(value.get("measurements", []) or [])
        return adapt_optical_ra_dec_observations(
            rows,
            object_id=str(value.get("object_id") or settings.get("object_id") or "target"),
            initial_jd_utc=float(value["initial_jd_utc"]),
        )
    if str(value.get("kind", "") or "") == "oel.optical_angle_packet":
        return validate_optical_angle_packet(value)
    rows = value.get("observations")
    if not isinstance(rows, list):
        raise ValueError("optical batch source must contain an observations list")
    initial_jd = value.get("initial_jd_utc", settings.get("initial_jd_utc"))
    if initial_jd is None and any(isinstance(row, Mapping) and row.get("time_jd_utc") is not None for row in rows):
        initial_jd = min(float(row["time_jd_utc"]) for row in rows if row.get("time_jd_utc") is not None)
    if initial_jd is None:
        raise ValueError("optical batch packet requires initial_jd_utc when rows use time_s")
    return adapt_optical_ra_dec_observations(
        rows,
        object_id=str(value.get("object_id") or settings.get("object_id") or "target"),
        initial_jd_utc=float(initial_jd),
    )


def resolve_settings(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    if method != METHODS[0]:
        raise ValueError(f"unsupported optical batch method {method!r}")
    source_map = require_sources(sources)
    out = dict(require_mapping(settings, field="settings"))
    if "method" in out:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    out.setdefault("observations", source_name(out, source_map, fields=_SOURCE_FIELDS))
    out.setdefault("measurement_model", "optical_ra_dec")
    solver = nested(out, "solver")
    out["solver"] = merge_defaults(
        solver,
        {
            "ambiguity_score_delta": 0.25,
            "max_hypotheses_to_refine": 8,
            "max_refinement_nfev": 48,
        },
    )
    if "fit_observation_count" not in out and not bool(out.get("fit_only", False)):
        source = source_name(out, source_map, fields=_SOURCE_FIELDS)
        if source is not None:
            rows = list(_packet(source_map[source], out).get("observations", []) or [])
            if len(rows) >= 4:
                declared_fit = [
                    row for row in rows if str(row.get("partition", "unassigned") or "unassigned").lower() == "fit"
                ]
                declared_holdout = [
                    row for row in rows if str(row.get("partition", "unassigned") or "unassigned").lower() == "holdout"
                ]
                out["fit_observation_count"] = (
                    len(declared_fit)
                    if declared_fit and declared_holdout
                    else max(3, len(rows) - max(1, len(rows) // 3))
                )
    return out


def validate(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    if method != METHODS[0]:
        raise ValueError(f"unsupported optical batch method {method!r}")
    source_map = require_sources(sources)
    raw_settings = require_mapping(settings, field="settings")
    allowed = set(_SOURCE_FIELDS) | {
        "object_id",
        "initial_jd_utc",
        "measurement_model",
        "fit_only",
        "fit_observation_count",
        "solver",
        "historical_case",
        "case_label",
        "ambiguity_score_delta",
        "max_hypotheses_to_refine",
        "max_refinement_nfev",
    }
    if unknown := set(raw_settings) - allowed:
        raise ValueError(f"unknown optical settings: {sorted(unknown)}")
    if unknown := set(nested(raw_settings, "solver")) - {
        "ambiguity_score_delta",
        "max_hypotheses_to_refine",
        "max_refinement_nfev",
    }:
        raise ValueError(f"unknown optical solver settings: {sorted(unknown)}")

    if "method" in raw_settings:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    name = source_name(raw_settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name], raw_settings)
    rows = list(packet.get("observations", []) or [])
    if len(rows) < 3:
        raise ValueError("optical batch requires at least three observations")
    fit_only = bool(raw_settings.get("fit_only", False))
    fit_count = raw_settings.get("fit_observation_count")
    if fit_count is None:
        declared_fit = [row for row in rows if str(row.get("partition", "unassigned") or "unassigned").lower() == "fit"]
        declared_holdout = [
            row for row in rows if str(row.get("partition", "unassigned") or "unassigned").lower() == "holdout"
        ]
        fit_count = (
            len(declared_fit) if declared_fit and declared_holdout else max(3, len(rows) - max(1, len(rows) // 3))
        )
    if isinstance(fit_count, bool) or not isinstance(fit_count, int):
        raise ValueError("optical fit_observation_count must be an integer")
    if fit_only:
        if fit_count != len(rows) or fit_count < 3:
            raise ValueError("optical fit_only requires all observations and at least three rows")
    elif not 3 <= fit_count < len(rows):
        raise ValueError("optical batch requires at least three fit rows and one holdout row")
    declared = [str(row.get("partition", "unassigned") or "unassigned").lower() for row in rows]
    if "excluded" in declared:
        raise ValueError("optical_batch does not accept excluded observations; remove them from the packet")
    if "fit" in declared or "holdout" in declared:
        expected = ["fit" if index < fit_count else "holdout" for index in range(len(rows))]
        for index, partition in enumerate(declared):
            if partition in {"fit", "holdout"} and partition != expected[index]:
                raise ValueError("optical packet partition labels must match the fit/holdout boundary")
    model = str(raw_settings.get("measurement_model", "optical_ra_dec") or "optical_ra_dec").lower()
    if model != "optical_ra_dec":
        raise ValueError("optical_batch requires measurement_model='optical_ra_dec'")
    solver = nested(raw_settings, "solver")
    for field in ("max_hypotheses_to_refine", "max_refinement_nfev"):
        value = raw_settings.get(field, solver.get(field, 8 if field.startswith("max_hypotheses") else 48))
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"optical {field} must be a positive integer")


def _solver_options(settings: Mapping[str, Any], fit_count: int) -> dict[str, Any]:
    solver = nested(settings, "solver")
    options: dict[str, Any] = {
        "fit_observation_count": fit_count,
        "ambiguity_score_delta": settings.get("ambiguity_score_delta", solver.get("ambiguity_score_delta", 0.25)),
        "max_hypotheses_to_refine": settings.get("max_hypotheses_to_refine", solver.get("max_hypotheses_to_refine", 8)),
        "max_refinement_nfev": settings.get("max_refinement_nfev", solver.get("max_refinement_nfev", 48)),
        "historical_case": bool(settings.get("historical_case", False)),
        "case_label": str(settings.get("case_label", "od_batch_optical")),
    }
    return options


def run(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    validate(method, settings, sources)
    source_map = require_sources(sources)
    name = source_name(settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name], settings)
    rows = list(packet.get("observations", []) or [])
    fit_count = settings.get("fit_observation_count")
    if fit_count is None:
        fit_count = max(3, len(rows) - max(1, len(rows) // 3))
    output = output_root(output_dir)
    if bool(settings.get("fit_only", False)):
        # The angles-only solver's fit-only mode is retained for explicit
        # callers, but a normal receipt requires a post-fit holdout and uses
        # the recovery wrapper below so a local covariance is recorded.
        from sim.estimation.initial_orbit import run_angles_only_iod

        report = run_angles_only_iod(
            packet,
            output_dir=output,
            fit_observation_count=int(fit_count),
            fit_only=True,
            robust_loss="huber",
            sigma_clip_threshold=6.0,
        )
    else:
        report = assess_optical_recovery(
            packet,
            output_dir=output,
            **_solver_options(settings, int(fit_count)),
        )
    common_report = dict(report)
    candidates = list(report.get("candidates", []) or [])
    best = next(
        (item for item in candidates if item.get("hypothesis_id") == report.get("best_fit_candidate_id")),
        candidates[0] if candidates else None,
    )
    if best is not None:
        holdout_predictions = [
            {**dict(item), "partition": "holdout"} for item in list(best.get("holdout_predictions", []) or [])
        ]
        common_report.update(
            {
                "covariance": best.get("state_covariance"),
                "parameter_names": ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"],
                "estimated_parameters": best.get("state_eci_km_s"),
                "fit_metrics": best.get("fit_metrics"),
                "holdout_metrics": best.get("holdout_metrics"),
                "residual_records": holdout_predictions,
            }
        )
    return make_result(
        method,
        settings,
        source_map,
        common_report,
        observations=rows,
        observation_fit_count=int(fit_count),
        adapter="optical_angles_only_batch",
        extra={"observation_source": name, "direct_evidence": report},
    )

"""ONP Cartesian batch OD receipt adapter."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sim.estimation.orbit_od_solver import solve_dynamics_orbit_determination
from sim.observations import ingest_observations, observation_packet_from_dict

from .od_batch_common import (
    load_json,
    make_result,
    merge_defaults,
    nested,
    output_root,
    require_mapping,
    require_sources,
    source_name,
    value_from,
)

METHODS = ("onp_batch",)
_SOURCE_FIELDS = ("observations", "observation_source", "packet", "source")


_DIRECT = (
    "object_id",
    "role",
    "scenario_name",
    "fit_duration_s",
    "holdout_duration_s",
    "dt_s",
    "estimate",
    "dynamics_model",
    "j2",
    "drag",
    "srp",
    "atmosphere_model",
    "orbit_force_model",
    "base_specs",
    "attitude_source",
    "attitude_mode",
    "attitude_body_axis",
    "attitude_controller",
    "attitude_history",
    "max_nfev",
    "robust_loss",
    "robust_f_scale",
    "sigma_clip_threshold",
    "prior_mean_native",
    "prior_covariance_native",
    "detect_maneuvers",
    "maneuver_frame",
    "max_maneuver_dv_m_s",
    "maneuver_min_delta_v_m_s",
    "maneuver_min_improvement_ratio",
    "maneuver_burn_duration_s",
    "maneuver_guard_observations",
    "maneuver_max_candidates",
    "maneuver_max_nfev",
    "numeric_backend",
    "covariance_scale_policy",
    "forecast_uncertainty",
    "forecast_process_noise",
    "fit_observation_covariance",
    "forecast_consider",
)


def resolve_settings(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    if method != METHODS[0]:
        raise ValueError(f"unsupported ONP batch method {method!r}")
    source_map = require_sources(sources)
    out = dict(require_mapping(settings, field="settings"))
    if "method" in out:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    out.setdefault("observations", source_name(out, source_map, fields=_SOURCE_FIELDS))
    packet = _packet(source_map[str(out["observations"])], out)
    rows = list(packet.get("observations", []) or [])
    declared_fit = [row for row in rows if str(row.get("partition", "unassigned")).lower() == "fit"]
    declared_holdout = [row for row in rows if str(row.get("partition", "unassigned")).lower() == "holdout"]
    if declared_fit and declared_holdout and "fit_duration_s" not in out:
        first_time = float(rows[0]["time_s"])
        out["fit_duration_s"] = float(declared_fit[-1]["time_s"]) - first_time
        if "holdout_duration_s" not in out:
            out["holdout_duration_s"] = float(rows[-1]["time_s"]) - float(declared_fit[-1]["time_s"])
    out.setdefault("propagator", "onp")
    out.setdefault("estimate", "state")
    propagation = nested(out, "propagation")
    for field in (
        "fit_duration_s",
        "holdout_duration_s",
        "dt_s",
        "dynamics_model",
        "j2",
        "drag",
        "srp",
        "atmosphere_model",
    ):
        if field in propagation:
            out.setdefault(field, propagation[field])
    out.setdefault("dynamics_model", "two_body")
    solver = nested(out, "solver")
    solver = merge_defaults(
        solver,
        {
            "max_nfev": 24,
            "robust_loss": "linear",
            "robust_f_scale": 1.0,
            "sigma_clip_threshold": None,
        },
    )
    out["solver"] = solver
    out.setdefault("numeric_backend", "rust")
    return out


def _packet(path: Path, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    raw = load_json(path)
    settings = dict(settings or {})
    if isinstance(raw, list):
        return ingest_observations(
            object_id=str(settings.get("object_id") or "target"),
            observations=raw,
            source_label=path.name,
            frame=str(settings.get("frame", "eci")),
            position_units=str(settings.get("position_units", "km")),
            velocity_units=str(settings.get("velocity_units", "km/s")),
            time_units=str(settings.get("time_units", "s")),
        ).to_dict()
    if not isinstance(raw, Mapping):
        raise ValueError("ONP batch observation source must be a JSON object or row list")
    if raw.get("kind") != "oel.observation_packet":
        rows = raw.get("observations", raw.get("rows"))
        if not isinstance(rows, list):
            raise ValueError("ONP batch source must contain an observation packet or observations list")
        return ingest_observations(
            object_id=str(raw.get("object_id") or settings.get("object_id") or "target"),
            observations=rows,
            source_label=str(raw.get("source") or path.name),
            frame=str(raw.get("frame") or settings.get("frame", "eci")),
            position_units=str(raw.get("position_units") or settings.get("position_units", "km")),
            velocity_units=str(raw.get("velocity_units") or settings.get("velocity_units", "km/s")),
            time_units=str(raw.get("time_units") or settings.get("time_units", "s")),
        ).to_dict()
    try:
        return observation_packet_from_dict(raw).to_dict()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ONP batch source is not a valid oel.observation_packet: {path}") from exc


def _options(settings: Mapping[str, Any], packet: Mapping[str, Any], output: Path) -> dict[str, Any]:
    # Keep this list explicit: receipt settings are never interpreted as
    # executable callables or forwarded wholesale to the solver.
    options: dict[str, Any] = {"output_dir": output}
    for name in _DIRECT:
        if name in settings:
            options[name] = settings[name]

    solver = nested(settings, "solver")
    for name in ("max_nfev", "robust_loss", "robust_f_scale", "sigma_clip_threshold"):
        if name not in options and name in solver:
            options[name] = solver[name]
    propagation = nested(settings, "propagation")
    if "dt_s" not in options and "step_s" in propagation:
        options["dt_s"] = propagation["step_s"]
    for name in (
        "fit_duration_s",
        "holdout_duration_s",
        "dt_s",
        "dynamics_model",
        "j2",
        "drag",
        "srp",
        "atmosphere_model",
    ):
        if name not in options and name in propagation:
            options[name] = propagation[name]
    force_model = settings.get("force_model")
    if "orbit_force_model" not in options and force_model is not None:
        options["orbit_force_model"] = force_model
    if "object_id" not in options:
        options["object_id"] = str(packet.get("object_id") or "target")
    if "scenario_name" not in options:
        options["scenario_name"] = "od_batch_onp"
    return options


def validate(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    if method != METHODS[0]:
        raise ValueError(f"unsupported ONP batch method {method!r}")
    source_map = require_sources(sources)
    raw_settings = require_mapping(settings, field="settings")
    allowed = (
        set(_SOURCE_FIELDS)
        | set(_DIRECT)
        | {
            "solver",
            "propagator",
            "frame",
            "position_units",
            "velocity_units",
            "time_units",
            "propagation",
            "force_model",
            "initial_state",
            "initial_state_eci_km_s",
        }
    )
    if unknown := set(raw_settings) - allowed:
        raise ValueError(f"unknown onp settings: {sorted(unknown)}")
    if unknown := set(nested(raw_settings, "solver")) - {
        "max_nfev",
        "robust_loss",
        "robust_f_scale",
        "sigma_clip_threshold",
    }:
        raise ValueError(f"unknown onp solver settings: {sorted(unknown)}")
    if unknown := set(nested(raw_settings, "propagation")) - {
        "fit_duration_s",
        "holdout_duration_s",
        "dt_s",
        "step_s",
        "dynamics_model",
        "j2",
        "drag",
        "srp",
        "atmosphere_model",
    }:
        raise ValueError(f"unknown ONP propagation settings: {sorted(unknown)}")

    if "method" in raw_settings:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    name = source_name(raw_settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name], raw_settings)
    observations = list(packet.get("observations", []) or [])
    if len(observations) < 2:
        raise ValueError("ONP batch requires at least two observations")
    declared = [str(row.get("partition", "unassigned") or "unassigned").lower() for row in observations]
    if "excluded" in declared:
        raise ValueError("onp_batch does not accept excluded observations; remove them from the packet")
    fit_duration = value_from(raw_settings, "fit", "duration_s")
    if fit_duration is None:
        fit_duration = raw_settings.get("fit_duration_s")
    if "holdout" in declared and fit_duration is None:
        raise ValueError("onp_batch requires fit_duration_s when the packet declares holdout observations")
    if fit_duration is not None:
        fit_boundary = float(observations[0]["time_s"]) + float(fit_duration)
        for row, partition in zip(observations, declared, strict=True):
            time_s = float(row["time_s"])
            if partition == "fit" and time_s > fit_boundary + 1.0e-9:
                raise ValueError("declared fit observation lies beyond fit_duration_s")
            if partition == "holdout" and time_s <= fit_boundary + 1.0e-9:
                raise ValueError("declared holdout observation lies inside the ONP fit boundary")
    propagator = str(raw_settings.get("propagator", "onp") or "onp").strip().lower()
    if propagator != "onp":
        raise ValueError("onp_batch requires propagator='onp'")
    if "initial_state" in raw_settings or "initial_state_eci_km_s" in raw_settings:
        raise ValueError(
            "onp_batch uses the existing observation-packet initial-state bootstrap; "
            "an inline initial state is not a supported standalone ONP input"
        )
    solver = nested(raw_settings, "solver")
    max_nfev = value_from(raw_settings, "solver", "max_nfev", 24)
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or not 1 <= max_nfev <= 10000:
        raise ValueError("ONP solver max_nfev must be an integer in [1, 10000]")
    robust_loss = str(value_from(raw_settings, "solver", "robust_loss", "linear") or "linear").lower()
    if robust_loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("ONP solver robust_loss is unsupported")
    for name_key in ("fit_duration_s", "holdout_duration_s", "dt_s"):
        value = value_from(raw_settings, "propagation", name_key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0
        ):
            raise ValueError(f"ONP {name_key} must be positive when supplied")
    # Force-model settings are checked by the native solver.  Reject only
    # obviously non-ONP propagators here so unsupported physics cannot be
    # silently substituted.
    if str(raw_settings.get("propagator", "onp") or "onp").lower() != "onp":
        raise ValueError("ONP batch does not accept a different propagator")
    _ = solver


def run(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    validate(method, settings, sources)
    source_map = require_sources(sources)
    name = source_name(settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name], settings)
    output = output_root(output_dir)
    options = _options(settings, packet, output)
    report = solve_dynamics_orbit_determination(packet, **options)
    common_report = dict(report)
    estimated_path = report.get("estimated_parameters_path")
    if estimated_path:
        path = Path(str(estimated_path)).expanduser()
        if path.is_file():
            try:
                estimated = load_json(path)
            except ValueError:
                estimated = {}
            if isinstance(estimated, Mapping):
                common_report.update(
                    {
                        "covariance_native": estimated.get("covariance"),
                        "data_covariance_native": estimated.get("data_only_covariance"),
                        "covariance_evidence": estimated.get("covariance_evidence"),
                    }
                )
    fit_count = report.get("fit_observation_count")
    if not isinstance(fit_count, int):
        fit_count = None
    return make_result(
        method,
        settings,
        source_map,
        common_report,
        observations=list(packet.get("observations", []) or []),
        observation_fit_count=fit_count,
        adapter="onp_cartesian_batch",
        extra={"observation_source": name, "direct_evidence": report},
    )

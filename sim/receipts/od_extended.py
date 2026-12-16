"""Versioned evidence adapters for the v1.6 extended OD families.

This module is intentionally an adapter, not an estimator.  It accepts a
resolved settings mapping and hashed input files, constructs the existing OEL
owner objects, and returns one small, JSON-safe scientific record.  Physics,
measurement models, covariance algebra, and handoff validation remain in the
estimation and interchange packages.

The input files are bounded JSON resources.  A resource may be a complete
family bundle or one of the named roles (``observations``, ``holdout``,
``model``, ``prior``, ``sites``, ``endpoints``).  The adapter deliberately
does not discover files, download data, or infer a truth state from a fit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

METHODS = (
    "earth_batch",
    "earth_ogp",
    "earth_sequential",
    "earth_joint",
    "mars_batch",
    "mars_sequential",
    "heliocentric_batch",
    "heliocentric_forecast",
    "cislunar_joint",
    "cislunar_sequential",
)

SCHEMA = "oel.od_extended_evidence.v1"


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _json_safe(value: Any) -> Any:
    """Convert owner results to strict JSON values without hiding NaNs."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError("extended OD evidence contains a non-finite numeric value")
        return result
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _json_safe(value.tolist())
    return str(value)


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"source {path} is not readable bounded JSON: {exc}") from exc


def _source_manifest(sources: Mapping[str, Path]) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for role, raw_path in sources.items():
        path = Path(raw_path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records[str(role)] = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "sha256": digest,
        }
    return records


def _read_sources(sources: Mapping[str, Path]) -> dict[str, Any]:
    resources: dict[str, Any] = {}
    for role, path in sources.items():
        resources[str(role)] = _load_json(Path(path))
    return resources


def _bundle(resources: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten named resources while retaining explicit role data.

    A complete bundle may contain a ``bundle`` or ``data`` object.  Direct
    named files are also accepted.  Earlier resources never overwrite a
    field supplied by a later, more specific role.
    """

    merged: dict[str, Any] = {}
    for role, value in resources.items():
        if isinstance(value, Mapping):
            nested = value.get("bundle", value.get("data"))
            if isinstance(nested, Mapping):
                for key, item in nested.items():
                    merged.setdefault(str(key), item)
            for key, item in value.items():
                if key not in {"bundle", "data"}:
                    merged.setdefault(str(key), item)
        if str(role) not in merged:
            merged[str(role)] = value
    # Explicit named resources are authoritative over fields copied from a
    # generic bundle, while keeping a complete top-level bundle usable.
    for role, value in resources.items():
        merged[str(role)] = value
    return merged


def _resource(bundle: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in bundle:
            value = bundle[name]
            if isinstance(value, Mapping) and name in value and len(value) == 1:
                return value[name]
            return value
    return None


def _settings_or_bundle(settings: Mapping[str, Any], bundle: Mapping[str, Any], name: str, *aliases: str) -> Any:
    if name in settings:
        value = settings[name]
        # YAML settings normally carry a logical data-source ID.  Resolve
        # that ID against the already-loaded resource bundle while leaving
        # inline mappings/lists untouched.
        if isinstance(value, str) and value in bundle:
            return bundle[value]
        return value
    for alias in aliases:
        if alias in settings:
            value = settings[alias]
            if isinstance(value, str) and value in bundle:
                return bundle[value]
            return value
    return _resource(bundle, name, *aliases)


def _nested_setting(settings: Mapping[str, Any], name: str, *sections: str, default: Any = None) -> Any:
    """Read a flat setting first, then the named typed sub-sections."""

    if name in settings:
        return settings[name]
    for section in sections:
        block = settings.get(section)
        if isinstance(block, Mapping) and name in block:
            return block[name]
    return default


def _observation_rows(value: Any, *, field: str = "observations") -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        for key in ("observations", "rows", "measurements", "data"):
            if key in value:
                return _observation_rows(value[key], field=field)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{field} must be a JSON list of observations")
    rows = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field}[{index}] must be an object")
        row = dict(item)
        partition = str(row.get("partition", row.get("disposition", "unassigned")) or "unassigned")
        if partition.strip().lower() not in {
            "fit",
            "holdout",
            "validation",
            "test",
            "excluded",
            "reject",
            "rejected",
            "unassigned",
        }:
            raise ValueError(f"{field}[{index}].partition must be fit, holdout, excluded, or unassigned")
        rows.append(row)
    if not rows:
        raise ValueError(f"{field} must not be empty")
    return rows


def _state6(value: Any, field: str = "state") -> np.ndarray:
    if isinstance(value, Mapping):
        if "values" in value:
            value = value["values"]
        else:
            position = value.get("position_km", value.get("position_inertial_km"))
            velocity = value.get("velocity_km_s", value.get("velocity_inertial_km_s"))
            if position is not None and velocity is not None:
                value = [*position, *velocity]
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 6 or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain six finite state values")
    return array


def _covariance(value: Any, size: int = 6, field: str = "covariance") -> np.ndarray:
    if value is None:
        if size >= 12:
            # Two six-component CR3BP spacecraft states, followed by optional
            # clock/bias terms.  These are conservative receipt defaults only;
            # a qualification run should declare the prior explicitly.
            diagonal = np.r_[np.tile([100.0**2] * 3 + [0.01**2] * 3, 2), np.ones(size - 12)]
        else:
            diagonal = np.r_[np.full(min(3, size), 1.0), np.full(max(0, size - 3), 1.0e-6)]
        return np.diag(diagonal)
    if isinstance(value, Mapping):
        value = value.get("matrix", value.get("values"))
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (size, size) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{field} must be a finite {size}x{size} matrix")
    matrix = 0.5 * (matrix + matrix.T)
    if np.min(np.linalg.eigvalsh(matrix)) < -1.0e-12:
        raise ValueError(f"{field} must be positive semidefinite")
    return matrix


def _partition_rows(
    rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fit: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for row in rows:
        partition = str(row.get("partition", row.get("disposition", "fit")) or "fit").strip().lower()
        if partition in {"holdout", "validation", "test"}:
            holdout.append(dict(row))
        elif partition not in {"excluded", "reject", "rejected"}:
            fit.append(dict(row))
    if not holdout:
        explicit_count = settings.get("holdout_count")
        if explicit_count is not None:
            count = int(explicit_count)
            if count < 0 or count >= len(fit):
                raise ValueError("holdout_count must leave at least one fit observation")
            holdout = fit[-count:] if count else []
            fit = fit[:-count] if count else fit
        elif settings.get("holdout_start_s") is not None:
            start = _finite(settings["holdout_start_s"], "holdout_start_s")
            holdout = [row for row in fit if _row_epoch(row) >= start]
            fit = [row for row in fit if _row_epoch(row) < start]
    if not fit:
        raise ValueError("at least one observation must remain in the fit partition")
    return fit, holdout


def _row_epoch(row: Mapping[str, Any]) -> float:
    for key in ("time_s", "epoch_s", "epoch"):
        if key in row:
            value = row[key]
            if isinstance(value, Mapping):
                value = value.get("value", value.get("seconds"))
            return _finite(value, key)
    raise ValueError("observation is missing an epoch")


def _row_id(row: Mapping[str, Any], index: int) -> str:
    for key in ("measurement_id", "observation_id", "id", "record_id"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    return f"observation-{index:04d}"


def _metrics(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not array.size:
        return {"count": 0, "rms": None, "max_abs": None}
    return {
        "count": int(array.size),
        "rms": float(np.sqrt(np.mean(array * array))),
        "max_abs": float(np.max(np.abs(array))),
    }


def _residual_record(
    identifier: str,
    row: Mapping[str, Any],
    observed: Any,
    predicted: Any,
    sigma: Any | None,
    partition: str,
    *,
    kind: str | None = None,
) -> dict[str, Any]:
    obs = np.asarray(observed, dtype=float).reshape(-1)
    pred = np.asarray(predicted, dtype=float).reshape(-1)
    residual = pred - obs
    if sigma is None:
        normalized = residual.copy()
    else:
        sig = np.asarray(sigma, dtype=float).reshape(-1)
        if sig.size == 1 and residual.size != 1:
            sig = np.repeat(sig, residual.size)
        normalized = residual / sig
    return {
        "id": identifier,
        "partition": partition,
        "epoch_s": _row_epoch(row),
        "kind": kind or str(row.get("kind", row.get("measurement_type", "measurement"))),
        "observed": obs.tolist(),
        "predicted": pred.tolist(),
        "residual": residual.tolist(),
        "normalized_residual": normalized.tolist(),
    }


def _covariance_evidence(
    matrix: Any,
    ordering: Sequence[str],
    units: Sequence[str],
    *,
    basis: str,
    epoch: Any = None,
    status: str = "available",
    calibrated: bool = False,
) -> dict[str, Any]:
    if matrix is None:
        return {
            "status": "unavailable",
            "reason": status,
            "ordering": list(ordering),
            "units": list(units),
            "basis": basis,
            "epoch": _json_safe(epoch),
            "calibrated": bool(calibrated),
        }
    array = np.asarray(matrix, dtype=float)
    symmetric = bool(array.ndim == 2 and array.shape[0] == array.shape[1] and np.all(np.isfinite(array)))
    psd = False
    minimum_eigenvalue = None
    if symmetric:
        if len(ordering) != array.shape[0]:
            raise ValueError("covariance ordering does not match matrix dimension")
        if units and len(units) != array.shape[0]:
            raise ValueError("covariance units do not match matrix dimension")
        array = 0.5 * (array + array.T)
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(array)))
        psd = bool(minimum_eigenvalue >= -1.0e-10)
    return {
        "status": status,
        "ordering": list(ordering),
        "units": list(units),
        "basis": basis,
        "epoch": _json_safe(epoch),
        "matrix": array.tolist() if symmetric else None,
        "symmetry_error": float(np.max(np.abs(array - array.T))) if symmetric else None,
        "minimum_eigenvalue": minimum_eigenvalue,
        "mathematically_valid": bool(symmetric and psd),
        "calibrated": bool(calibrated),
        "calibration_scope": None,
    }


def _common(
    method: str,
    source_manifest: Mapping[str, Any],
    *,
    model: Mapping[str, Any],
    frame: str,
    time_system: str,
    fit: Mapping[str, Any],
    residuals: Sequence[Mapping[str, Any]],
    covariance: Mapping[str, Any],
    holdout: Mapping[str, Any],
    forecast: Mapping[str, Any] | None = None,
    handoff: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fit_records = list(residuals)
    norm = [item for record in fit_records for item in record.get("normalized_residual", [])]
    fit_payload = {**dict(fit), "records": list(fit_records)}
    result = {
        "schema_version": SCHEMA,
        "schema": SCHEMA,
        "kind": "oel.od_extended_evidence",
        "method": method,
        "adapter": method,
        "status": "completed",
        "model": {**dict(model), "frame": frame, "time_system": time_system},
        "sources": deepcopy(dict(source_manifest)),
        "fit": {**fit_payload, "residual_metrics": _metrics(norm)},
        "residuals": {
            "count": len(fit_records),
            "records": fit_records,
            "units": "native measurement units and sigma-normalized components",
        },
        "covariance": dict(covariance),
        "holdout": dict(holdout),
        "forecast": None if forecast is None else dict(forecast),
        "handoff": {"status": "not_available", "reason": "no maintained product owner for this family"}
        if handoff is None
        else dict(handoff),
        "diagnostics": {} if diagnostics is None else dict(diagnostics),
    }
    covariance_data = dict(covariance)
    result["parameters"] = {
        "ordering": list(covariance_data.get("ordering", []) or []),
        "units": list(covariance_data.get("units", []) or []),
        "values": fit.get("solution_state", fit.get("parameter_values")),
    }
    result["solver"] = fit.get("solver", result["diagnostics"].get("solver"))
    result["direct_solver_parity"] = {
        "status": "direct_owner_used",
        "fit_residuals_from_owner_model": True,
        "holdout_assimilated": False,
    }
    result["evidence_status"] = (
        "ready"
        if result["fit"].get("count", 0) and result["covariance"].get("status") != "unavailable"
        else "review_required"
    )
    return _json_safe(result)


def _write_result(result: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "od_extended_result.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(result), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    result = deepcopy(dict(result))
    result["artifact"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return result


def _planetary_state_spec(
    settings: Mapping[str, Any], bundle: Mapping[str, Any], default: Sequence[float]
) -> np.ndarray:
    model_spec = _settings_or_bundle(settings, bundle, "model")
    if not isinstance(model_spec, Mapping):
        model_spec = {}
    value = settings.get("initial_state", model_spec.get("initial_state"))
    if isinstance(value, str) and value in bundle:
        value = bundle[value]
    if value is None:
        value = _resource(bundle, "initial_state")
    return _state6(default if value is None else value, "initial_state")


def _build_mars_model(settings: Mapping[str, Any], bundle: Mapping[str, Any], state: np.ndarray, duration: float):
    from sim.estimation.mars_od import mars_od_model

    spec = _settings_or_bundle(settings, bundle, "model")
    spec = dict(spec or {}) if isinstance(spec, Mapping) else {}
    return mars_od_model(
        duration_s=max(duration, _finite(spec.get("duration_s", duration), "duration_s")),
        gravity_model=str(spec.get("gravity_model", spec.get("gravity", "point_mass"))),
        max_degree=int(spec.get("max_degree", 20)),
        initial_jd_utc=float(spec.get("initial_jd_utc", 2457065.5)),
        initial_state=state,
        integrator=str(spec.get("integrator", "rkf78")),
        step_s=float(spec.get("step_s", 30.0)),
    )


def _build_sun_model(settings: Mapping[str, Any], bundle: Mapping[str, Any], state: np.ndarray, duration: float):
    from sim.config.scenario_yaml import scenario_config_from_dict
    from sim.estimation.od_dynamics import PlanetaryONP

    spec = _settings_or_bundle(settings, bundle, "model")
    spec = dict(spec or {}) if isinstance(spec, Mapping) else {}
    initial_jd_utc = float(spec.get("initial_jd_utc", 2457065.5))
    gravity = spec.get("gravity", {"model": "point_mass"})
    if isinstance(gravity, str):
        gravity = {"model": gravity}
    duration_value = max(duration, float(spec.get("duration_s", duration)))
    dt_value = float(spec.get("dt_s", 30.0))
    if dt_value <= 0.0 or abs(duration_value / dt_value - round(duration_value / dt_value)) > 1.0e-10:
        # The scenario loader owns the integer-multiple timing contract.  A
        # receipt adapter must preserve the requested arc while selecting one
        # valid output step, not bypass that validation.
        dt_value = duration_value
    raw = {
        "scenario_name": "od_extended_heliocentric",
        "objects": {
            "probe": {
                "kind": "satellite",
                "runtime_profile": "trajectory_only",
                "specs": {"mass_kg": 100.0, "cd": 0.0, "drag_area_m2": 0.0, "cr": 0.0, "srp_area_m2": 0.0},
                "initial_state": {
                    "position_inertial_km": state[:3].tolist(),
                    "velocity_inertial_km_s": state[3:].tolist(),
                },
            }
        },
        "simulator": {
            "central_body": "sun",
            "initial_jd_utc": initial_jd_utc,
            "duration_s": duration_value,
            "dt_s": dt_value,
            "planetary": {"gravity": gravity},
            "dynamics": {"orbit": {"integrator": str(spec.get("integrator", "rkf78"))}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }
    return PlanetaryONP(scenario_config_from_dict(raw), "probe")


def _prior(
    settings: Mapping[str, Any], bundle: Mapping[str, Any], model: Any, default_state: np.ndarray, size: int = 6
):
    from sim.estimation import CartesianEstimate

    spec = _settings_or_bundle(settings, bundle, "prior", "initial_estimate")
    spec = dict(spec or {}) if isinstance(spec, Mapping) else {}
    state = _state6(spec.get("state", spec.get("values", default_state)), "prior.state")
    covariance = _covariance(spec.get("covariance"), size=6, field="prior.covariance")
    return CartesianEstimate(model.frame(float(spec.get("epoch_s", 0.0))), state, covariance)


def _build_mars_sites(settings: Mapping[str, Any], bundle: Mapping[str, Any], model: Any) -> dict[str, Any]:
    from sim.estimation.mars_od import mars_relay_site, mars_surface_site, synthetic_earth_station_site

    raw = _settings_or_bundle(settings, bundle, "sites", "stations")
    if raw is None:
        raw = [{"name": "earth-station", "kind": "earth_station"}]
    if isinstance(raw, Mapping):
        raw = [raw]
    result = {}
    for index, item in enumerate(raw):
        spec = dict(item)
        name = str(spec.get("name", f"site-{index}"))
        coverage = tuple(spec.get("coverage_s", (0.0, model.duration_s)))
        kind = str(spec.get("kind", "earth_station"))
        if kind == "mars_surface":
            site = mars_surface_site(
                model,
                name,
                latitude_deg=float(spec.get("latitude_deg", 0.0)),
                longitude_deg=float(spec.get("longitude_deg", 0.0)),
                altitude_km=float(spec.get("altitude_km", 0.0)),
                coverage_s=coverage,
                position_sigma_km=float(spec.get("position_sigma_km", 0.01)),
            )
        elif kind == "relay":
            site = mars_relay_site(
                model,
                name,
                _state6(spec.get("initial_state"), f"sites[{index}].initial_state"),
                coverage_s=coverage,
                position_sigma_km=float(spec.get("position_sigma_km", 0.001)),
            )
        else:
            site = synthetic_earth_station_site(
                name,
                position_km=spec.get("position_km", (2.0e4, -1.0e4, 6.0e3)),
                velocity_km_s=spec.get("velocity_km_s", (-0.20, 0.12, 0.04)),
                coverage_s=coverage,
                position_sigma_km=float(spec.get("position_sigma_km", 0.02)),
            )
        result[name] = site
    if not result:
        raise ValueError("at least one Mars site is required")
    return result


def _mars_rows(rows: Sequence[Mapping[str, Any]]):
    from sim.estimation.mars_od import MarsTrackingObservation

    parsed = []
    for index, row in enumerate(rows):
        covariance = row.get("covariance")
        if covariance is None:
            sigma = row.get("sigma", 1.0)
            value = np.asarray(row.get("value"), dtype=float).reshape(-1)
            covariance = np.diag(np.repeat(float(sigma), value.size) ** 2)
        parsed.append(
            MarsTrackingObservation(
                str(row.get("measurement_id", _row_id(row, index))),
                str(row["site"]),
                _row_epoch(row),
                str(row["kind"]),
                np.asarray(row["value"], dtype=float),
                np.asarray(covariance, dtype=float),
                light_time=bool(row.get("light_time", True)),
                corrections=str(row.get("corrections", "GEOMETRIC")),
                metadata=dict(row.get("metadata", {}) or {}),
            )
        )
    return tuple(parsed)


def _run_mars(
    method: str, settings: Mapping[str, Any], resources: Mapping[str, Any], source_manifest: Mapping[str, Any]
):
    from sim.estimation.mars_od import (
        filter_mars_tracking,
        fit_mars_tracking,
        predict_mars_observation,
        score_mars_holdout,
    )

    bundle = _bundle(resources)
    raw = _settings_or_bundle(settings, bundle, "observations", "tracking")
    fit_raw, holdout_raw = _partition_rows(_observation_rows(raw), settings)
    external_holdout = _settings_or_bundle(settings, bundle, "holdout", "validation")
    if external_holdout is not None:
        holdout_raw = _observation_rows(external_holdout, field="holdout")
    all_rows = _mars_rows([*fit_raw, *holdout_raw])
    fit_count = len(fit_raw)
    fit_rows = all_rows[:fit_count]
    holdout_rows = all_rows[fit_count:]
    duration = max([_row_epoch(row) for row in [*fit_raw, *holdout_raw]] or [7200.0]) + 1.0
    state = _planetary_state_spec(settings, bundle, (5000.0, 0.0, 100.0, 0.0, 2.85, 0.05))
    model = _build_mars_model(settings, bundle, state, duration)
    # A named site is still required by the native owner even for the small
    # synthetic/default case.  If the caller supplied only the observation
    # ledger, preserve its site identifiers and use the documented synthetic
    # Earth endpoint geometry for each one; never silently rename a row.
    if _settings_or_bundle(settings, bundle, "sites", "stations") is None:
        default_names = []
        for row in [*fit_raw, *holdout_raw]:
            name = str(row.get("site", ""))
            if name and name not in default_names:
                default_names.append(name)
        settings_for_sites = dict(settings)
        settings_for_sites["sites"] = [{"name": name, "kind": "earth_station"} for name in default_names]
        sites = _build_mars_sites(settings_for_sites, bundle, model)
    else:
        sites = _build_mars_sites(settings, bundle, model)
    prior = _prior(settings, bundle, model, state)
    estimator = str(_nested_setting(settings, "estimator", "filter", default="ekf"))
    if method == "mars_sequential":
        # Filtering is causal: withheld rows are scored only after the last
        # fit update and are never passed to the owner as measurements.
        history = filter_mars_tracking(model, prior, fit_rows, sites, estimator=estimator)
        final = history.smoothed[-1] if history.smoothed else history.filtered[-1]
        cov = _covariance_evidence(
            final.covariance,
            ("x", "y", "z", "vx", "vy", "vz"),
            ("km", "km", "km", "km/s", "km/s", "km/s"),
            basis="native Mars tracking sequential posterior",
            epoch=final.frame.elapsed_s,
        )
        records = []
        for _index, (row, prediction, innovation, normalized) in enumerate(
            zip(fit_rows, history.predictions, history.innovations, history.normalized_innovations, strict=True)
        ):
            records.append(
                {
                    "id": row.measurement_id,
                    "partition": "fit",
                    "epoch_s": row.epoch_s,
                    "kind": row.kind,
                    "observed": row.value.tolist(),
                    "predicted": prediction.value.tolist(),
                    "residual": (-np.asarray(innovation)).tolist(),
                    "normalized_residual": (-np.asarray(normalized)).tolist(),
                }
            )
        holdout_records = []
        for _index, row in enumerate(holdout_rows):
            predicted_state = model.propagate(final.state, final.frame.elapsed_s, row.epoch_s)
            prediction = predict_mars_observation(
                model,
                predicted_state,
                sites[row.site],
                row.epoch_s,
                row.kind,
                light_time=row.light_time,
                carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
                state_epoch_s=row.epoch_s,
            )
            holdout_records.append(
                _residual_record(
                    row.measurement_id,
                    row.to_dict(),
                    row.value,
                    prediction.value,
                    np.sqrt(np.diag(row.covariance)),
                    "holdout",
                    kind=row.kind,
                )
            )
        holdout_metrics = _metrics([x for record in holdout_records for x in record["normalized_residual"]])
        holdout = {
            "status": "evaluated" if holdout_records else "not_evaluated",
            "count": len(holdout_records),
            "records": holdout_records,
            "metrics": holdout_metrics,
        }
        return _common(
            method,
            source_manifest,
            model={"family": "mars", "estimator": estimator, "integrator": str(settings.get("integrator", "rkf78"))},
            frame="Mars/J2000/TAI",
            time_system="TAI-relative seconds",
            fit={"count": fit_count, "solution_state": final.state.tolist(), "solution_epoch_s": final.frame.elapsed_s},
            residuals=records,
            covariance=cov,
            holdout=holdout,
            diagnostics={"filtered_count": len(history.filtered), "smoothed_count": len(history.smoothed)},
        )

    fit = fit_mars_tracking(
        model,
        prior,
        fit_rows,
        sites,
        estimate_parameters=tuple(settings.get("estimate_parameters", settings.get("parameters", ())) or ()),
        max_nfev=int(_nested_setting(settings, "max_nfev", "solver", default=40)),
        robust_loss=str(_nested_setting(settings, "robust_loss", "solver", default="linear")),
    )
    records = []
    for row in fit_rows:
        prediction = predict_mars_observation(
            model,
            fit.posterior.state,
            sites[row.site],
            row.epoch_s,
            row.kind,
            light_time=row.light_time,
            carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
        )
        records.append(
            _residual_record(
                row.measurement_id,
                row.to_dict(),
                row.value,
                prediction.value,
                np.sqrt(np.diag(row.covariance)),
                "fit",
                kind=row.kind,
            )
        )
    holdout_records = []
    for row in holdout_rows:
        prediction = predict_mars_observation(
            model,
            fit.posterior.state,
            sites[row.site],
            row.epoch_s,
            row.kind,
            light_time=row.light_time,
            carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
        )
        holdout_records.append(
            _residual_record(
                row.measurement_id,
                row.to_dict(),
                row.value,
                prediction.value,
                np.sqrt(np.diag(row.covariance)),
                "holdout",
                kind=row.kind,
            )
        )
    fit_evidence = fit.evidence
    covariance = _covariance_evidence(
        fit.covariance,
        ("x", "y", "z", "vx", "vy", "vz", *fit.parameter_values.keys()),
        ("km", "km", "km", "km/s", "km/s", "km/s", *(["native"] * len(fit.parameter_values))),
        basis="native Mars batch posterior including declared prior",
        epoch=fit.posterior.frame.elapsed_s,
    )
    holdout_values = [value for record in holdout_records for value in record["normalized_residual"]]
    holdout = {
        "status": "evaluated" if holdout_records else "not_evaluated",
        "count": len(holdout_records),
        "records": holdout_records,
        "metrics": _metrics(holdout_values),
    }
    return _common(
        method,
        source_manifest,
        model={
            "family": "mars",
            "estimator": "batch_least_squares",
            "integrator": str(settings.get("integrator", "rkf78")),
        },
        frame="Mars/J2000/TAI",
        time_system="TAI-relative seconds",
        fit={
            "count": len(fit_rows),
            "solution_state": fit.posterior.state.tolist(),
            "solution_epoch_s": fit.posterior.frame.elapsed_s,
            "success": bool(fit.success),
            "cost": float(fit_evidence.cost),
            "nfev": int(fit_evidence.nfev),
            "parameter_values": dict(fit.parameter_values),
        },
        residuals=records,
        covariance=covariance,
        holdout=holdout,
        diagnostics={
            "solver": fit.summary(),
            "native_holdout_score": score_mars_holdout(model, fit, holdout_rows, sites) if holdout_rows else None,
        },
    )


def _endpoint(name: str, spec: Mapping[str, Any], duration: float):
    from sim.estimation.heliocentric_od import SUN_FRAME, HeliocentricEndpoint

    state = _state6(
        spec.get("state", spec.get("initial_state", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))), f"endpoint {name} state"
    )
    velocity = state[3:].copy()
    position = state[:3].copy()
    coverage = tuple(spec.get("coverage_s", (0.0, duration)))
    return HeliocentricEndpoint(
        str(name),
        SUN_FRAME,
        (float(coverage[0]), float(coverage[1])),
        lambda t, position=position, velocity=velocity: np.r_[position + float(t) * velocity, velocity],
        corrections=str(spec.get("corrections", "NONE")),
        epoch_anchor=str(spec.get("epoch_anchor", "JDUTC:2457065.5")),
    )


def _heliocentric_rows(rows: Sequence[Mapping[str, Any]], endpoints: Mapping[str, Any]):
    from sim.estimation.heliocentric_od import HeliocentricObservation

    parsed = []
    for row in rows:
        observer_name = str(row.get("observer", row.get("endpoint", next(iter(endpoints)))))
        endpoint = endpoints[observer_name]
        kind = str(row["kind"])
        value = row["value"]
        sigma = row["sigma"]
        parsed.append(
            HeliocentricObservation(
                kind,
                _row_epoch(row),
                value,
                sigma,
                endpoint,
                light_time=bool(row.get("light_time", False)),
                carrier_hz=row.get("carrier_hz"),
                count_start_s=row.get("count_start_s"),
                count_stop_s=row.get("count_stop_s"),
            )
        )
    return tuple(parsed)


def _run_heliocentric(
    method: str, settings: Mapping[str, Any], resources: Mapping[str, Any], source_manifest: Mapping[str, Any]
):
    from sim.estimation.heliocentric_od import (
        fit_heliocentric_arc,
        predict_heliocentric_encounter,
        predict_heliocentric_observation,
    )

    bundle = _bundle(resources)
    raw = _settings_or_bundle(settings, bundle, "observations", "tracking")
    fit_raw, holdout_raw = _partition_rows(_observation_rows(raw), settings)
    external_holdout = _settings_or_bundle(settings, bundle, "holdout", "validation")
    if external_holdout is not None:
        holdout_raw = _observation_rows(external_holdout, field="holdout")
    all_raw = [*fit_raw, *holdout_raw]
    forecast_settings = settings.get("forecast", {}) if isinstance(settings.get("forecast", {}), Mapping) else {}
    duration = max([_row_epoch(row) for row in all_raw] or [1800.0])
    if forecast_settings.get("stop_s") is not None:
        duration = max(duration, _finite(forecast_settings["stop_s"], "forecast.stop_s"))
    duration += 1.0
    endpoint_raw = _settings_or_bundle(settings, bundle, "endpoints", "observers")
    if endpoint_raw is None:
        endpoint_raw = {
            "earth": {"state": [140000000.0, 2000000.0, 0.0, 0.1, 29.0, 0.0], "coverage_s": (0.0, duration)}
        }
    if isinstance(endpoint_raw, Sequence) and not isinstance(endpoint_raw, (str, bytes, bytearray)):
        endpoint_raw = {str(item.get("name", f"endpoint-{i}")): item for i, item in enumerate(endpoint_raw)}
    endpoints = {str(name): _endpoint(str(name), dict(spec), duration) for name, spec in dict(endpoint_raw).items()}
    rows = _heliocentric_rows(all_raw, endpoints)
    fit_rows = rows[: len(fit_raw)]
    holdout_rows = rows[len(fit_raw) :]
    state = _planetary_state_spec(settings, bundle, (150000000.0, 0.0, 0.0, 0.0, 29.733, 0.0))
    model = _build_sun_model(settings, bundle, state, duration)
    prior = _prior(settings, bundle, model, state)
    fit = fit_heliocentric_arc(
        model,
        prior,
        fit_rows,
        max_nfev=int(_nested_setting(settings, "max_nfev", "solver", default=80)),
    )
    records = []
    for index, row in enumerate(fit_rows):
        prediction = predict_heliocentric_observation(model, fit.estimate, row)
        records.append(
            _residual_record(
                f"observation-{index:04d}",
                fit_raw[index],
                fit_raw[index].get("value"),
                prediction,
                row.sigma,
                "fit",
                kind=row.kind,
            )
        )
    holdout_records = []
    for index, row in enumerate(holdout_rows):
        prediction = predict_heliocentric_observation(model, fit.estimate, row)
        holdout_records.append(
            _residual_record(
                f"holdout-{index:04d}",
                holdout_raw[index],
                holdout_raw[index].get("value"),
                prediction,
                row.sigma,
                "holdout",
                kind=row.kind,
            )
        )
    forecast: dict[str, Any] | None = None
    if method == "heliocentric_forecast" or settings.get("forecast") is not None:
        forecast_spec = dict(forecast_settings)
        target_spec = forecast_spec.get("target", _resource(bundle, "target"))
        if target_spec is None:
            forecast = {"status": "not_available", "reason": "forecast target endpoint was not declared"}
        else:
            target = _endpoint(str(target_spec.get("name", "target")), target_spec, duration)
            encounter = predict_heliocentric_encounter(
                model,
                fit.estimate,
                target,
                start_s=float(forecast_spec.get("start_s", 0.0)),
                stop_s=float(forecast_spec.get("stop_s", duration)),
                coarse_samples=int(forecast_spec.get("coarse_samples", 101)),
                covariance_samples=int(forecast_spec.get("covariance_samples", 0)),
                rng_seed=int(forecast_spec.get("rng_seed", 20261213)),
                encounter_radius_km=forecast_spec.get("encounter_radius_km"),
            )
            # Preserve the native encounter disposition (for example
            # ``refined`` or ``boundary_closest_approach``); the adapter's
            # evidence status separately records that the forecast was run.
            forecast = {**_json_safe(encounter), "evidence_status": "evaluated"}
    covariance = _covariance_evidence(
        fit.result.covariance_native,
        ("x", "y", "z", "vx", "vy", "vz"),
        ("km", "km", "km", "km/s", "km/s", "km/s"),
        basis="native heliocentric batch posterior including declared prior",
        epoch=fit.estimate.frame.elapsed_s,
    )
    holdout_values = [value for record in holdout_records for value in record["normalized_residual"]]
    return _common(
        method,
        source_manifest,
        model={
            "family": "heliocentric",
            "estimator": "batch_least_squares",
            "integrator": str(settings.get("integrator", "rkf78")),
        },
        frame="NAIF:10/J2000/TT",
        time_system="TT-relative seconds",
        fit={
            "count": len(fit_rows),
            "solution_state": fit.estimate.state.tolist(),
            "success": bool(fit.result.success),
            "cost": float(fit.result.cost),
            "nfev": int(fit.result.nfev),
        },
        residuals=records,
        covariance=covariance,
        holdout={
            "status": "evaluated" if holdout_records else "not_evaluated",
            "records": holdout_records,
            **_metrics(holdout_values),
        },
        forecast=forecast,
        diagnostics={"observer_count": len(endpoints), "light_time_rows": sum(bool(row.light_time) for row in rows)},
    )


def _cislunar_rows(rows: Sequence[Mapping[str, Any]]):
    from sim.estimation.cislunar_od import CislunarObservation

    parsed = []
    for row in rows:
        parsed.append(
            CislunarObservation(
                time_s=_row_epoch(row),
                kind=str(row["kind"]),
                value=row["value"],
                sigma=row["sigma"],
                source=str(row.get("source", "a")),
                target=str(row.get("target", "b")),
                station_body=str(row.get("station_body", "earth")),
                station_latitude_rad=float(row.get("station_latitude_rad", 0.0)),
                station_longitude_rad=float(row.get("station_longitude_rad", 0.0)),
                station_radius_km=row.get("station_radius_km"),
                minimum_elevation_deg=float(row.get("minimum_elevation_deg", 5.0)),
                clocked=bool(row.get("clocked", True)),
                bias_name=row.get("bias_name"),
                sensor_name=str(row.get("sensor_name", "sensor")),
                arc_id=str(row.get("arc_id", "arc-0")),
                arrival_time_s=row.get("arrival_time_s"),
            )
        )
    return tuple(parsed)


def _run_cislunar(
    method: str, settings: Mapping[str, Any], resources: Mapping[str, Any], source_manifest: Mapping[str, Any]
):
    from sim.estimation.cislunar_od import (
        CislunarCR3BP,
        filter_cislunar_joint_od,
        fit_cislunar_joint_od,
        joint_state_parameter_names,
    )

    bundle = _bundle(resources)
    raw = _settings_or_bundle(settings, bundle, "observations", "tracking")
    fit_raw, holdout_raw = _partition_rows(_observation_rows(raw), settings)
    external_holdout = _settings_or_bundle(settings, bundle, "holdout", "validation")
    if external_holdout is not None:
        holdout_raw = _observation_rows(external_holdout, field="holdout")
    all_raw = [*fit_raw, *holdout_raw]
    duration = max([_row_epoch(row) for row in all_raw] or [3600.0]) + 1.0
    model_spec = _settings_or_bundle(settings, bundle, "model")
    model_spec = dict(model_spec or {}) if isinstance(model_spec, Mapping) else {}
    model = CislunarCR3BP(
        duration,
        integrator=str(model_spec.get("integrator", "dopri5")),
        adaptive_atol=float(model_spec.get("adaptive_atol", 1.0e-9)),
        adaptive_rtol=float(model_spec.get("adaptive_rtol", 1.0e-9)),
        numeric_backend=str(model_spec.get("numeric_backend", "python")),
        reference_angle_rad=float(model_spec.get("reference_angle_rad", 0.0)),
    )
    parsed = _cislunar_rows(all_raw)
    fit_rows, holdout_rows = parsed[: len(fit_raw)], parsed[len(fit_raw) :]
    names = tuple(settings.get("bias_names", ()))
    estimate_clocks = bool(settings.get("estimate_clocks", True))
    expected = len(joint_state_parameter_names(estimate_clocks=estimate_clocks, bias_names=names))
    prior_spec = _settings_or_bundle(settings, bundle, "prior", "initial_estimate")
    prior_spec = dict(prior_spec or {}) if isinstance(prior_spec, Mapping) else {}
    prior_value = prior_spec.get("state", prior_spec.get("values"))
    if prior_value is None:
        from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s

        prior_value = np.hstack(
            (cr3bp_halo_seed_state_km_s(family="l1_large"), cr3bp_halo_seed_state_km_s(family="nrho"))
        )
        if estimate_clocks:
            prior_value = np.hstack((prior_value, np.zeros(4)))
        prior_value = np.hstack((prior_value, np.zeros(len(names))))
    prior_state = np.asarray(prior_value, dtype=float).reshape(-1)
    if prior_state.size != expected:
        raise ValueError(f"cislunar prior state has {prior_state.size} values; expected {expected}")
    prior_covariance = _covariance(prior_spec.get("covariance"), size=expected, field="prior.covariance")
    if method == "cislunar_sequential":
        process_noise = settings.get("process_noise")
        if isinstance(process_noise, Mapping):
            process_noise = process_noise.get("matrix", process_noise.get("values"))
        history = filter_cislunar_joint_od(
            model,
            prior_state,
            prior_covariance,
            fit_rows,
            estimator=str(_nested_setting(settings, "estimator", "filter", default="ekf")),
            process_noise=process_noise,
            bias_names=names,
            estimate_clocks=estimate_clocks,
        )
        final_state = history.smoothed_states[-1] if history.smoothed_states else history.records[-1].filtered_state
        final_cov = (
            history.smoothed_covariances[-1]
            if history.smoothed_covariances
            else history.records[-1].filtered_covariance
        )
        records = []
        for index, record in enumerate(history.records):
            row = record.observation
            records.append(
                {
                    "id": f"observation-{index:04d}",
                    "partition": "fit",
                    "epoch_s": row.time_s,
                    "kind": row.kind,
                    "observed": row.value.tolist(),
                    "predicted": (row.value - record.innovation).tolist(),
                    "residual": (-record.innovation).tolist(),
                    "normalized_residual": (record.innovation / row.sigma).tolist(),
                }
            )
        covariance = _covariance_evidence(
            final_cov,
            joint_state_parameter_names(estimate_clocks=estimate_clocks, bias_names=names),
            ["km"] * 6 + ["km/s"] * 6 + (["s", "1/s", "s", "1/s"] if estimate_clocks else []) + ["native"] * len(names),
            basis="native cislunar CR3BP sequential posterior",
            epoch=max(row.time_s for row in fit_rows),
        )
        holdout_records = []
        if holdout_rows:
            from sim.estimation.cislunar_od import predict_cislunar_observation

            fit_epoch = max(row.time_s for row in fit_rows)
            for index, row in enumerate(holdout_rows):
                predicted_state = model.propagate(final_state, fit_epoch, row.time_s)
                predicted = predict_cislunar_observation(
                    model,
                    predicted_state,
                    row,
                    bias_names=names,
                    estimate_clocks=estimate_clocks,
                )
                holdout_records.append(
                    _residual_record(
                        f"holdout-{index:04d}",
                        holdout_raw[index],
                        row.value,
                        predicted,
                        row.sigma,
                        "holdout",
                        kind=row.kind,
                    )
                )
        holdout = {
            "status": "evaluated" if holdout_records else "not_evaluated",
            "count": len(holdout_records),
            "records": holdout_records,
            "metrics": _metrics([value for record in holdout_records for value in record["normalized_residual"]]),
        }
        return _common(
            method,
            source_manifest,
            model={"family": "cislunar_cr3bp", "estimator": history.estimator, "integrator": model.integrator},
            frame="Earth-Moon rotating CR3BP state",
            time_system="CR3BP-relative seconds",
            fit={
                "count": len(fit_rows),
                "solution_state": final_state.tolist(),
                "solution_epoch_s": max(row.time_s for row in fit_rows),
            },
            residuals=records,
            covariance=covariance,
            holdout=holdout,
            diagnostics={"filtered_count": len(history.records), "smoothed_count": len(history.smoothed_states)},
        )
    result = fit_cislunar_joint_od(
        model,
        prior_state,
        prior_covariance,
        fit_rows,
        estimate_clocks=estimate_clocks,
        bias_names=names,
        max_nfev=int(_nested_setting(settings, "max_nfev", "solver", default=40)),
        robust_loss=str(_nested_setting(settings, "robust_loss", "solver", default="linear")),
    )
    from sim.estimation.cislunar_od import predict_cislunar_observation

    records = []
    for index, row in enumerate(fit_rows):
        predicted = predict_cislunar_observation(
            model, model.state_at(result.state, row.time_s), row, bias_names=names, estimate_clocks=estimate_clocks
        )
        records.append(
            _residual_record(
                f"observation-{index:04d}", fit_raw[index], row.value, predicted, row.sigma, "fit", kind=row.kind
            )
        )
    holdout_records = []
    for index, row in enumerate(holdout_rows):
        predicted = predict_cislunar_observation(
            model, model.state_at(result.state, row.time_s), row, bias_names=names, estimate_clocks=estimate_clocks
        )
        holdout_records.append(
            _residual_record(
                f"holdout-{index:04d}", holdout_raw[index], row.value, predicted, row.sigma, "holdout", kind=row.kind
            )
        )
    covariance = _covariance_evidence(
        result.covariance,
        result.parameter_names,
        ["km"] * 6 + ["km/s"] * 6 + (["s", "1/s", "s", "1/s"] if estimate_clocks else []) + ["native"] * len(names),
        basis="native cislunar CR3BP joint batch posterior including declared prior",
        epoch=0.0,
    )
    holdout_values = [value for record in holdout_records for value in record["normalized_residual"]]
    return _common(
        method,
        source_manifest,
        model={"family": "cislunar_cr3bp", "estimator": "joint_batch_least_squares", "integrator": model.integrator},
        frame="Earth-Moon rotating CR3BP state",
        time_system="CR3BP-relative seconds",
        fit={
            "count": len(fit_rows),
            "solution_state": result.state.tolist(),
            "success": bool(result.batch.success),
            "cost": float(result.batch.cost),
            "nfev": int(result.batch.nfev),
            "parameter_order": list(result.parameter_names),
            "ambiguity_status": result.ambiguity_status,
            "observability": result.observability,
        },
        residuals=records,
        covariance=covariance,
        holdout={
            "status": "evaluated" if holdout_records else "not_evaluated",
            "count": len(holdout_records),
            "records": holdout_records,
            "metrics": _metrics(holdout_values),
        },
        diagnostics={
            "weighted_rms": float(result.weighted_rms),
            "data_rank": int(result.data_rank),
            "data_full_rank": bool(result.data_full_rank),
        },
    )


def _earth_packet(settings: Mapping[str, Any], resources: Mapping[str, Any], bundle: Mapping[str, Any]):
    from sim.observations import observation_packet_from_dict

    raw = _settings_or_bundle(settings, bundle, "observations", "packet", "tracking")
    if isinstance(raw, Mapping) and isinstance(raw.get("packet"), Mapping):
        raw = raw["packet"]
    if not isinstance(raw, Mapping):
        raise ValueError("Earth methods require a complete oel.observation_packet source")
    return observation_packet_from_dict(raw)


def _earth_partition(
    rows: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    *,
    holdout_to_end_if_omitted: bool = False,
) -> tuple[list[int], list[int], float, float]:
    """Apply the same time window used by the Earth OD owners.

    The Earth owners select fit and holdout rows from durations; packet
    partition labels are only a declaration that must agree with that
    selection.  Keeping the selection here prevents the receipt from
    reporting rows outside ``holdout_duration_s`` as scored evidence.
    """

    if not rows:
        raise ValueError("Earth OD requires observations")
    times = [_finite(row["time_s"], "observation.time_s") for row in rows]
    first_time = times[0]
    fit_value = _nested_setting(settings, "fit_duration_s", "fit", "propagation")
    if fit_value is None:
        fit_block = settings.get("fit")
        if isinstance(fit_block, Mapping):
            fit_value = fit_block.get("duration_s")
    fit_duration = max(times) - first_time if fit_value is None else _finite(fit_value, "fit_duration_s")
    if fit_duration <= 0.0:
        raise ValueError("fit_duration_s must be positive")
    holdout_value = _nested_setting(settings, "holdout_duration_s", "holdout", "validation")
    if holdout_value is None:
        holdout_block = settings.get("holdout")
        if isinstance(holdout_block, Mapping):
            holdout_value = holdout_block.get("duration_s")
    if holdout_value is None and holdout_to_end_if_omitted and fit_value is not None:
        # Sequential OD historically treated every row after an explicit fit
        # boundary as holdout when no holdout duration was supplied.  Retain
        # that contract while allowing an explicit duration to bound it.
        holdout_duration = max(0.0, max(times) - first_time - fit_duration)
    else:
        holdout_duration = 0.0 if holdout_value is None else _finite(holdout_value, "holdout_duration_s")
    if holdout_duration < 0.0:
        raise ValueError("holdout_duration_s must be nonnegative")

    fit_end = first_time + fit_duration
    holdout_end = fit_end + holdout_duration
    fit_indices: list[int] = []
    holdout_indices: list[int] = []
    for index, (row, time_s) in enumerate(zip(rows, times, strict=True)):
        partition = str(row.get("partition", "unassigned") or "unassigned").strip().lower()
        if partition in {"excluded", "reject", "rejected"}:
            raise ValueError("Earth OD does not accept excluded observations")
        if partition in {"holdout", "validation", "test"}:
            if fit_value is None:
                raise ValueError("declared holdout observations require fit_duration_s")
            if time_s <= fit_end + 1.0e-9:
                raise ValueError("declared holdout observation is at or before the fit boundary")
            if time_s > holdout_end + 1.0e-9:
                raise ValueError("declared holdout observation lies beyond holdout_duration_s")
        elif partition == "fit" and time_s > fit_end + 1.0e-9:
            raise ValueError("declared fit observation lies beyond fit_duration_s")

        if time_s <= fit_end + 1.0e-9:
            fit_indices.append(index)
        elif time_s <= holdout_end + 1.0e-9:
            holdout_indices.append(index)

    if len(fit_indices) < 2:
        raise ValueError("Earth OD requires at least two fit observations")
    return fit_indices, holdout_indices, float(fit_duration), float(holdout_duration)


def _earth_result(
    method: str,
    settings: Mapping[str, Any],
    resources: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    output_dir: Path,
):
    from sim.estimation.orbit_od_solver import solve_dynamics_orbit_determination

    bundle = _bundle(resources)
    packet = _earth_packet(settings, resources, bundle)
    rows = packet.observations
    fit_indices, holdout_indices, fit_duration, holdout_duration = _earth_partition(rows, settings)
    solver_kwargs = {
        "output_dir": output_dir,
        "scenario_name": str(settings.get("scenario_name", f"od_extended_{method}")),
        "fit_duration_s": float(fit_duration),
        "holdout_duration_s": float(holdout_duration),
        "dt_s": float(_nested_setting(settings, "dt_s", "propagation", default=30.0)),
        "estimate": str(_nested_setting(settings, "estimate", "solver", default="state")),
        "dynamics_model": str(_nested_setting(settings, "dynamics_model", "propagation", default="two_body")),
        "j2": bool(_nested_setting(settings, "j2", "propagation", default=False)),
        "drag": bool(_nested_setting(settings, "drag", "propagation", default=False)),
        "srp": bool(_nested_setting(settings, "srp", "propagation", default=False)),
        "max_nfev": int(_nested_setting(settings, "max_nfev", "solver", default=24)),
        "robust_loss": str(_nested_setting(settings, "robust_loss", "solver", default="linear")),
        "robust_f_scale": float(_nested_setting(settings, "robust_f_scale", "solver", default=1.0)),
        "sigma_clip_threshold": _nested_setting(settings, "sigma_clip_threshold", "solver", default=None),
        "numeric_backend": str(_nested_setting(settings, "numeric_backend", "propagation", default="rust")),
        "covariance_scale_policy": str(
            _nested_setting(settings, "covariance_scale_policy", "covariance", default="conservative")
        ),
        "forecast_uncertainty": bool(_nested_setting(settings, "forecast_uncertainty", "forecast", default=False)),
        "forecast_process_noise": _nested_setting(settings, "forecast_process_noise", "forecast", default=None),
        "forecast_consider": _nested_setting(settings, "forecast_consider", "forecast", default=None),
    }
    if settings.get("prior_mean_native") is not None:
        solver_kwargs["prior_mean_native"] = settings["prior_mean_native"]
    if settings.get("prior_covariance_native") is not None:
        solver_kwargs["prior_covariance_native"] = settings["prior_covariance_native"]
    report = solve_dynamics_orbit_determination(packet, **solver_kwargs)
    fit_ids = [_row_id(rows[index], index) for index in fit_indices]
    holdout_ids = [_row_id(rows[index], index) for index in holdout_indices]
    audit = dict(report.get("residual_audit", {}) or {})
    residual_records = []
    for item in list(audit.get("records", []) or []):
        record = dict(item)
        record.setdefault("id", record.get("observation_id", record.get("index", len(residual_records))))
        residual_records.append(record)
    covariance_raw = None
    estimated_path = output_dir / "estimated_parameters.json"
    estimated: dict[str, Any] = {}
    if estimated_path.is_file():
        estimated = _load_json(estimated_path)
        covariance_raw = estimated.get("covariance")
    estimated_parameters = list(estimated.get("parameters", []) or [])
    parameter_names = tuple(str(item.get("name", "")) for item in estimated_parameters if isinstance(item, Mapping))
    parameter_units = tuple(
        str(item.get("unit", "native")) for item in estimated_parameters if isinstance(item, Mapping)
    )
    covariance_status = str((estimated.get("covariance_evidence", {}) or {}).get("status", "available"))
    covariance = _covariance_evidence(
        covariance_raw,
        parameter_names,
        parameter_units,
        basis="native Earth ONP batch parameter posterior",
        epoch=report.get("epoch_evaluation"),
        status=covariance_status,
    )
    handoff = dict(report.get("state_estimate_product_emission", {}) or {})
    if not handoff:
        handoff = {"status": "not_available", "reason": "batch state product emission was not reported"}
    return _common(
        method,
        source_manifest,
        model={
            "family": "earth",
            "estimator": "onp_batch_least_squares",
            "dynamics_model": report.get("dynamics_model", ""),
        },
        frame="ECI",
        time_system="UTC-relative seconds",
        fit={
            "count": len(fit_ids),
            "ids": fit_ids,
            "solution": report.get("estimated_parameters", {}),
            "success": bool(dict(report.get("solver", {}) or {}).get("success", False)),
            "fit_duration_s": float(fit_duration),
        },
        residuals=residual_records,
        covariance=covariance,
        holdout={
            "status": "evaluated" if holdout_ids else "not_evaluated",
            "count": len(holdout_ids),
            "ids": holdout_ids,
            "metrics": report.get("holdout_metrics", {}),
        },
        forecast=report.get("forecast_uncertainty"),
        handoff=handoff,
        diagnostics={"direct_solver_report": report, "source_observation_count": len(rows)},
    )


def _earth_sequential(
    method: str,
    settings: Mapping[str, Any],
    resources: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    output_dir: Path,
):
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.dynamics.orbit.propagator import OrbitPropagator
    from sim.estimation.sequential_od import SequentialODConfig, SequentialProcessNoise, run_sequential_orbit_od
    from sim.observations import observation_packet_from_dict

    bundle = _bundle(resources)
    packet = _earth_packet(settings, resources, bundle)
    rows = packet.observations
    fit_indices, holdout_indices, _fit_duration, _holdout_duration = _earth_partition(
        rows, settings, holdout_to_end_if_omitted=True
    )
    fit_rows = [rows[index] for index in fit_indices]
    holdout_rows = [rows[index] for index in holdout_indices]
    if len(fit_rows) < 3:
        raise ValueError("Earth sequential OD requires at least three fit observations")
    packet_data = packet.to_dict()
    packet_data["observations"] = fit_rows
    packet_fit = observation_packet_from_dict(packet_data)
    first = fit_rows[0]
    initial_state = settings.get("initial_state_eci_km_s", settings.get("initial_state"))
    if initial_state is None:
        initial_state = [*first["position_eci_km"], *(first.get("velocity_eci_km_s") or [0.0, 0.0, 0.0])]
    covariance = settings.get("initial_covariance", np.diag([1.0] * 3 + [1.0e-6] * 3).tolist())
    process_spec = dict(settings.get("process_noise", {}) or {})
    process_noise = SequentialProcessNoise(
        model=str(process_spec.get("model", "white_acceleration")),
        spectral_density=tuple(process_spec.get("spectral_density", (0.0, 0.0, 0.0))),
    )
    config = SequentialODConfig(
        estimator=str(_nested_setting(settings, "estimator", "filter", default="ekf")),
        process_noise=process_noise,
        numeric_backend=str(_nested_setting(settings, "numeric_backend", "propagation", default="rust")),
        reinitialize_after_maneuver=False,
    )
    propagator = OrbitPropagator(
        integrator=str(_nested_setting(settings, "integrator", "propagation", default="rk4")),
        numeric_backend=config.numeric_backend,
    )
    context = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=float(settings.get("mass_kg", 100.0)))
    report = run_sequential_orbit_od(
        packet_fit,
        initial_state_eci_km_s=initial_state,
        initial_covariance=covariance,
        config=config,
        propagator=propagator,
        orbit_context=context,
        output_dir=output_dir,
    )
    records = []
    for index, row in enumerate(list(report.get("records", []) or [])):
        source_row = fit_rows[index]
        innovation = np.asarray(row.get("innovation", []), dtype=float)
        sigma = np.r_[
            np.repeat(float(source_row.get("position_sigma_km", 1.0) or 1.0), 3),
            np.repeat(float(source_row.get("velocity_sigma_km_s", 1.0e-3) or 1.0e-3), 3),
        ]
        records.append(
            {
                "id": _row_id(source_row, index),
                "partition": "fit",
                "epoch_s": row.get("time_s", source_row.get("time_s", index)),
                "kind": "eci_position_velocity" if "innovation" in row else "state",
                "observed": row.get("observed_measurement", []),
                "predicted": row.get("predicted_measurement", []),
                "residual": (-innovation).tolist(),
                "normalized_residual": (-innovation / sigma).tolist(),
            }
        )
    final = list(report.get("records", []) or [])[-1] if report.get("records") else {}
    final_cov = final.get("smoothed_covariance", final.get("filtered_covariance", final.get("covariance")))
    holdout_records = []
    final_state = np.asarray(final.get("smoothed_state", final.get("filtered_state", initial_state)), dtype=float)
    final_time = float(final.get("time_s", fit_rows[-1]["time_s"]))
    for index, row in enumerate(holdout_rows):
        epoch = _finite(row["time_s"], "holdout.time_s")
        predicted_state = propagator.propagate(
            final_state,
            epoch - final_time,
            final_time,
            np.zeros(3),
            {},
            context,
        )
        observed = np.r_[row["position_eci_km"], row.get("velocity_eci_km_s", [])]
        predicted = predicted_state if len(observed) == 6 else predicted_state[:3]
        sigma = np.r_[
            np.repeat(float(row.get("position_sigma_km", 1.0) or 1.0), 3),
            np.repeat(float(row.get("velocity_sigma_km_s", 1.0e-3) or 1.0e-3), 3),
        ][: len(observed)]
        holdout_records.append(
            _residual_record(
                _row_id(row, index),
                row,
                observed,
                predicted,
                sigma,
                "holdout",
                kind="eci_position_velocity" if len(observed) == 6 else "eci_position",
            )
        )
    handoff = dict(report.get("state_estimate_products_emission", {}) or {})
    if not handoff:
        handoff = {
            "status": "not_available",
            "reason": "sequential state-product emission was not reported by the owner",
        }
    return _common(
        method,
        source_manifest,
        model={
            "family": "earth",
            "estimator": report.get("estimator", _nested_setting(settings, "estimator", "filter", default="ekf")),
            "integrator": _nested_setting(settings, "integrator", "propagation", default="rk4"),
        },
        frame="ECI",
        time_system="UTC-relative seconds",
        fit={"count": len(fit_rows), "solution_state": final_state.tolist(), "solution_epoch_s": final.get("time_s")},
        residuals=records,
        covariance=_covariance_evidence(
            final_cov,
            ("x", "y", "z", "vx", "vy", "vz"),
            ("km", "km", "km", "km/s", "km/s", "km/s"),
            basis="native Earth sequential smoothed posterior",
            epoch=final.get("time_s"),
        ),
        holdout={
            "status": "evaluated" if holdout_records else "not_evaluated",
            "count": len(holdout_records),
            "records": holdout_records,
            "metrics": _metrics([value for record in holdout_records for value in record["normalized_residual"]]),
        },
        handoff=handoff,
        diagnostics={"direct_solver_report": report},
    )


def _run_earth(
    method: str,
    settings: Mapping[str, Any],
    resources: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    output_dir: Path,
):
    if method == "earth_sequential":
        return _earth_sequential(method, settings, resources, source_manifest, output_dir)
    if method == "earth_ogp":
        return _earth_ogp(method, settings, resources, source_manifest, output_dir)
    return _earth_result(method, settings, resources, source_manifest, output_dir)


def _ogp_product_identity(product):
    """Preserve orbit, quality, disposition and lineage across local reissuance."""
    from .core import digest

    normalized = deepcopy(product)
    normalized.pop("product_id", None)
    normalized.pop("created_utc", None)
    normalized["freshness"].pop("evaluated_utc", None)
    normalized["producer"].pop("run_id", None)
    # The report contains absolute output paths. Its scientific contents
    # are already represented by the solver report and the review rows.
    normalized["payload"]["estimator_evidence"].pop("source_report_sha256", None)
    for artifact in normalized["provenance"]["source_artifacts"]:
        if artifact["artifact_id"] == "ogp_od_report":
            for key in ("path", "size_bytes", "sha256"):
                artifact.pop(key, None)
    return digest(normalized)


def _earth_ogp(
    method: str,
    settings: Mapping[str, Any],
    resources: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    output_dir: Path,
):
    """Run the maintained native-TEME OGP owner and preserve its product."""

    from sim.estimation.ogp_od import run_ogp_pv_packet

    bundle = _bundle(resources)
    packet = _settings_or_bundle(settings, bundle, "ogp_packet", "observations", "packet")
    if isinstance(packet, Mapping) and isinstance(packet.get("packet"), Mapping):
        packet = packet["packet"]
    if not isinstance(packet, Mapping):
        raise ValueError("earth_ogp requires an oel_ogp_pv_observation_packet source")
    prepared = deepcopy(dict(packet))
    fit_options = dict(prepared.get("fit_options", {}) or {})
    direct_option_names = (
        "position_sigma_km",
        "velocity_sigma_km_s",
        "covariance_blocks",
        "fit_until_jd_utc",
        "parameterization",
        "estimate_bstar",
        "bstar_prior_sigma",
        "estimate_epoch_offset",
        "epoch_offset_prior_sigma_s",
        "max_nfev",
        "robust_loss",
        "robust_f_scale",
        "sigma_clip_threshold",
        "validation_reference",
        "propagation_backend",
    )
    for name in direct_option_names:
        if name in settings:
            fit_options[name] = settings[name]
    if isinstance(settings.get("solver"), Mapping):
        for name in ("max_nfev", "robust_loss", "robust_f_scale", "sigma_clip_threshold"):
            if name in settings["solver"]:
                fit_options[name] = settings["solver"][name]
    if "fit_until_jd_utc" not in fit_options and settings.get("fit_duration_s") is not None:
        observations = list(prepared.get("observations", []) or [])
        if observations:
            fit_options["fit_until_jd_utc"] = (
                float(observations[0]["jd_utc"]) + float(settings["fit_duration_s"]) / 86400.0
            )
    prepared["fit_options"] = fit_options
    report = run_ogp_pv_packet(prepared, output_dir=output_dir)
    grouped: dict[str, dict[str, Any]] = {}
    for item in list(report.get("residual_records", []) or []):
        key = str(item.get("observation_id", len(grouped)))
        group = grouped.setdefault(
            key,
            {
                "id": key,
                "partition": str(item.get("partition", "fit")),
                "epoch_s": float(item.get("jd_utc", 0.0)),
                "kind": str(item.get("measurement_type", "teme_position_velocity")),
                "frame": str(item.get("frame", "TEME")),
                "observed": [],
                "predicted": [],
                "residual": [],
                "normalized_residual": [],
            },
        )
        group["observed"].append(item.get("observed"))
        group["predicted"].append(item.get("predicted"))
        group["residual"].append(item.get("residual"))
        group["normalized_residual"].append(item.get("normalized_residual", item.get("whitened_residual")))
    residual_records = list(grouped.values())
    parameter_names = tuple(str(item) for item in list(report.get("parameter_names", []) or []))
    parameter_units = tuple(str(item) for item in list(report.get("parameter_units", []) or []))
    covariance = _covariance_evidence(
        report.get("covariance_native"),
        parameter_names,
        parameter_units,
        basis="native OGP mean-element parameter posterior",
        epoch=report.get("template_elements", {}).get("epoch_jd_utc"),
        status=str((report.get("covariance_evidence", {}) or {}).get("status", "available")),
    )
    product_path = output_dir / "fitted_ogp_mean_element_product.json"
    handoff = {
        "status": "emitted" if product_path.is_file() else "not_available",
        "product_path": str(product_path),
        "product_id": None,
    }
    if product_path.is_file():
        try:
            product = _load_json(product_path)
            handoff["product_id"] = product["product_id"]
            handoff["product_semantic_sha256"] = _ogp_product_identity(product)
        except ValueError:
            handoff["status"] = "review_required"
    metrics = dict(report.get("state_space_metrics", {}) or {})
    return _common(
        method,
        source_manifest,
        model={
            "family": "earth",
            "estimator": "ogp_mean_elements_least_squares",
            "regime": report.get("ogp_regime"),
            "propagator": report.get("propagator_name"),
        },
        frame="TEME",
        time_system="UTC Julian date",
        fit={
            "count": int(report.get("fit_sample_count", 0) or 0),
            "success": bool((report.get("solver", {}) or {}).get("success", False)),
            "cost": float((report.get("solver", {}) or {}).get("final_cost", 0.0)),
            "parameter_order": list(parameter_names),
            "estimated_elements": report.get("estimated_elements"),
        },
        residuals=residual_records,
        covariance=covariance,
        holdout={
            "status": str((report.get("quality_gates", {}) or {}).get("holdout_evidence_status", "not_evaluated")),
            "count": int(report.get("holdout_sample_count", 0) or 0),
            "metrics": metrics.get("final_holdout", {}),
        },
        handoff=handoff,
        diagnostics={"direct_solver_report": report},
    )


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate the receipt adapter contract without executing a solver."""

    if method not in METHODS:
        raise ValueError(f"unsupported extended OD method {method!r}; choose one of {METHODS}")
    if not isinstance(settings, dict):
        raise TypeError("settings must be a dict")
    if "method" in settings:
        raise ValueError("settings must be analysis.orbit_determination with method removed")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources must be a non-empty dict[str, Path]")
    if any(not isinstance(role, str) or not role.strip() for role in sources):
        raise ValueError("source roles must be non-empty strings")
    for role, raw_path in sources.items():
        if not isinstance(raw_path, Path):
            raise TypeError(f"source {role!r} must be a resolved pathlib.Path")
        path = raw_path.expanduser()
        if not path.is_absolute():
            raise ValueError(f"source {role!r} must be an absolute resolved path")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"source {role!r} does not exist: {path}")
        _load_json(path)
    resources = _read_sources(sources)
    bundle = _bundle(resources)
    if method.startswith("earth"):
        raw = (
            _settings_or_bundle(settings, bundle, "ogp_packet", "observations", "packet", "tracking")
            if method == "earth_ogp"
            else _settings_or_bundle(settings, bundle, "observations", "packet", "tracking")
        )
        if not isinstance(raw, Mapping):
            raise ValueError("Earth methods require an observation packet object")
        if method == "earth_ogp":
            candidate = raw.get("packet", raw) if isinstance(raw, Mapping) else raw
            if (
                int(candidate.get("schema_version", 0) or 0) != 1
                or candidate.get("kind") != "oel.ogp_pv_observation_packet"
            ):
                raise ValueError("earth_ogp requires kind='oel.ogp_pv_observation_packet' schema_version=1")
            if str(settings.get("propagator", "ogp") or "ogp").strip().lower() != "ogp":
                raise ValueError("earth_ogp requires propagator='ogp'")
        else:
            from sim.observations import observation_packet_from_dict

            observation_packet_from_dict(raw.get("packet", raw) if isinstance(raw, Mapping) else raw)
    else:
        raw = _settings_or_bundle(settings, bundle, "observations", "tracking")
        _observation_rows(raw)
        if method.startswith(("mars", "heliocentric")):
            model_spec = _settings_or_bundle(settings, bundle, "model")
            declared_state = settings.get("initial_state")
            if declared_state is None and isinstance(model_spec, Mapping):
                declared_state = model_spec.get("initial_state")
            if declared_state is None:
                declared_state = _resource(bundle, "initial_state")
            if declared_state is None:
                raise ValueError(
                    f"{method} requires an explicit initial_state in settings or the declared model source"
                )
        if method.startswith("cislunar"):
            prior_spec = _settings_or_bundle(settings, bundle, "prior", "initial_estimate")
            if not isinstance(prior_spec, Mapping) or prior_spec.get("state", prior_spec.get("values")) is None:
                raise ValueError(f"{method} requires an explicit prior.state in settings or the declared prior source")
    if method.startswith("heliocentric"):
        endpoints = _settings_or_bundle(settings, bundle, "endpoints", "observers")
        if endpoints is not None and not isinstance(endpoints, (Mapping, Sequence)):
            raise ValueError("heliocentric endpoints must be a mapping or list")
    if method.startswith("cislunar") and "prior" in settings:
        prior = settings["prior"]
        if (
            isinstance(prior, Mapping)
            and prior.get("state") is not None
            and not np.all(np.isfinite(np.asarray(prior["state"], dtype=float)))
        ):
            raise ValueError("cislunar prior state must be finite")


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict:
    """Execute one extended OD owner and emit a JSON-ready evidence record."""

    validate(method, settings, sources)
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")
    output_root = output_dir.expanduser().resolve()
    if output_root.is_symlink():
        raise ValueError("output_dir must not be a symlink")
    if output_root.exists() and not output_root.is_dir():
        raise ValueError(f"output_dir must be a directory: {output_root}")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output_dir must be absent or empty: {output_root}")
    resources = _read_sources(sources)
    manifest = _source_manifest(sources)
    if method.startswith("earth"):
        result = _run_earth(method, settings, resources, manifest, output_root)
    elif method.startswith("mars"):
        result = _run_mars(method, settings, resources, manifest)
    elif method.startswith("heliocentric"):
        result = _run_heliocentric(method, settings, resources, manifest)
    elif method.startswith("cislunar"):
        result = _run_cislunar(method, settings, resources, manifest)
    else:  # pragma: no cover - guarded by validate
        raise ValueError(f"unsupported extended OD method {method!r}")
    if _source_manifest(sources) != manifest:
        raise ValueError("declared extended OD source bytes changed during the fit; refusing unverifiable evidence")
    return _write_result(result, output_root)


__all__ = ["METHODS", "SCHEMA", "run", "validate"]

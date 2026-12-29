"""Portable receipts for standalone tracking orbit-determination studies.

The receipt layer is intentionally thin.  It resolves the source files named by
``data_sources`` and delegates estimation to the maintained OD owners.  It does
not contain a second measurement model, fit a calibration from a holdout, or
turn a fitted orbit into truth.  The four method names below are the stable
dispatch surface used by the v1.6 standalone-OD YAML authoring path.

``slr`` uses the ILRS CRD/normal-point owner, ``slr_precision`` selects the
source-bound precision GLS owner, ``slr_pooled`` applies a frozen six-component
pooled covariance calibration, ``radiometric`` uses the native
one-way/coherent radio model through the continuous tracking owner, and
``specialized_tracking`` routes an existing public tracking problem to its
declared solver (reduced TDM, Pro tracking, or continuous tracking).

The module deliberately does not import private validation packets.  A real
LAGEOS or LARES run can be supplied as a normal source bundle, but the receipt
contains only the declared source digests and the solver's scientific evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Keep this a tuple: callers use it for deterministic discovery and schema
# generation.  Do not derive it from a dictionary or a filesystem listing.
METHODS = ("slr", "slr_precision", "slr_pooled", "radiometric", "specialized_tracking")

SCHEMA = "oel.od_receipt.v1"
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_SLR_PROBLEM_SCHEMA = "oel.pro_slr_od_problem.v1"
_CONTINUOUS_SCHEMA = "oel.tracking_od_continuous.v1"
_PRO_TRACKING_SCHEMA = "oel.pro_tracking_od_problem.v1"
_PUBLIC_TRACKING_SCHEMA = "oel.tracking_od_problem.v1"
_PRECISION_SLR_FIELDS = {
    "slr",
    "laser",
    "problem",
    "source",
    "observation_source",
    "earth_orientation",
    "earth_orientation_path",
    "eop",
    "eop_path",
    "gravity",
    "gravity_path",
    "de440",
    "de440_path",
    "center_of_mass",
    "center_of_mass_offsets_km",
    "precision",
    "target_properties",
    "initial_state_eci_km_km_s",
    # Direct CRD authoring uses the same typed problem fields as the Pro SLR
    # owner. A JSON problem source remains the preferred portable form.
    "schema_version",
    "name",
    "object",
    "object_id",
    "station_catalog",
    "measurement",
    "template_tle",
    "windows",
    "batch",
    "sequential",
    "crd_source_name",
    "crd_sha256",
}
_PRECISION_OPTION_FIELDS = {
    "degree",
    "order",
    "step_s",
    "station_tide_system",
    "apply_station_tides",
    "apply_pole_tide",
    "pole_model",
    "include_session_drift",
    "process_scale",
    "excess_sampling_scale",
    "station_scale",
    "session_scale",
    "coordinate_scale",
    "max_iterations",
}
_PRECISION_TARGET_PROPERTIES = {"mass_kg", "area_m2", "cr"}


class OdReceiptError(ValueError):
    """Raised when an OD receipt request is not executable."""


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise OdReceiptError(f"{field} must be finite")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OdReceiptError(f"{field} must be finite") from exc
    if not math.isfinite(parsed):
        raise OdReceiptError(f"{field} must be finite")
    return parsed


def _jsonable(value: Any) -> Any:
    """Return a JSON-safe copy and reject non-finite scientific evidence."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise OdReceiptError("OD evidence contains a non-finite number")
    return value


def _digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest_mapping(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _digest_bytes(encoded)


def _source_receipt(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise OdReceiptError(f"could not read data source {path}: {exc}") from exc
    if not data:
        raise OdReceiptError(f"data source {path} is empty")
    if len(data) > _MAX_SOURCE_BYTES:
        raise OdReceiptError(f"data source {path} exceeds {_MAX_SOURCE_BYTES} bytes")
    return {"path": str(path), "bytes": len(data), "sha256": _digest_bytes(data)}


def _normal_sources(sources: Mapping[str, Path]) -> dict[str, Path]:
    if not isinstance(sources, Mapping) or not sources:
        raise OdReceiptError("sources must be a non-empty mapping of logical IDs to paths")
    normalized: dict[str, Path] = {}
    for key, raw in sources.items():
        if not isinstance(key, str) or not key.strip():
            raise OdReceiptError("source logical IDs must be non-empty strings")
        if not isinstance(raw, Path):
            raise OdReceiptError(f"sources[{key!r}] must be a resolved pathlib.Path")
        path = raw.expanduser().absolute()
        if path.is_symlink() or not path.is_file():
            raise OdReceiptError(f"source {key!r} is not a regular file: {path}")
        normalized[key] = path
    return normalized


def _setting_source(settings: Mapping[str, Any], sources: Mapping[str, Path], *names: str) -> Path | None:
    """Resolve a logical source reference without accepting an ambient path."""

    for name in names:
        value = settings.get(name)
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise OdReceiptError(f"settings.{name} must name a declared data source")
            if value not in sources:
                raise OdReceiptError(f"settings.{name} refers to undeclared data source {value!r}")
            return sources[value]
    lowered = {str(key).lower(): value for key, value in sources.items()}
    for name in names:
        key = str(name).lower()
        if key in lowered:
            return lowered[key]
    return None


def _source_by_suffix(sources: Mapping[str, Path], suffixes: Sequence[str]) -> Path | None:
    candidates = [path for path in sources.values() if path.suffix.lower() in set(suffixes)]
    return candidates[0] if len(candidates) == 1 else None


def _source_for(
    method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], *, role: str = "observations"
) -> Path:
    if method in {"slr", "slr_precision", "slr_pooled"}:
        candidate = _setting_source(settings, sources, role, "slr", "laser", "problem", "source", "observation_source")
        if candidate is None:
            candidate = _source_by_suffix(sources, (".np2", ".crd", ".json"))
    elif method == "radiometric":
        candidate = _setting_source(
            settings, sources, role, "radiometric", "radio", "tracking", "problem", "source", "observation_source"
        )
        if candidate is None:
            candidate = _source_by_suffix(sources, (".json", ".tdm", ".kvn"))
    else:
        candidate = _setting_source(
            settings, sources, role, "tracking", "tdm", "problem", "source", "observation_source"
        )
        if candidate is None:
            candidate = _source_by_suffix(sources, (".json", ".tdm", ".kvn"))
    if candidate is None:
        raise OdReceiptError(f"{method} requires one unambiguous {role} source")
    return candidate


def _read_json(path: Path) -> dict[str, Any]:
    return _read_json_bytes(path)[0]


def _read_json_bytes(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        data = path.read_bytes()
        value = json.loads(
            data.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token))
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise OdReceiptError(f"source {path} is not finite JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise OdReceiptError(f"source {path} must contain a JSON object")
    return dict(value), data


def _schema(value: Mapping[str, Any]) -> str:
    return str(value.get("schema", value.get("schema_version", "")))


def _peek_schema(path: Path) -> str:
    if path.suffix.lower() not in {".json", ".tdm", ".kvn"}:
        return ""
    if path.suffix.lower() != ".json":
        return "text"
    try:
        return _schema(_read_json(path))
    except OdReceiptError:
        return ""


def _calibration_source(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> Path | None:
    explicit = _setting_source(settings, sources, "calibration", "pooled_calibration", "covariance_calibration")
    if explicit is not None:
        return explicit
    candidates = [path for path in sources.values() if path.name.lower().endswith(".calibration.json")]
    return candidates[0] if len(candidates) == 1 else None


def _precision_resources(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> tuple[Path, Path, Path | None]:
    """Resolve the immutable files required by the precision SLR owner."""

    gravity = _setting_source(settings, sources, "gravity", "gravity_path")
    eop = _setting_source(settings, sources, "earth_orientation", "earth_orientation_path", "eop", "eop_path")
    de440 = _setting_source(settings, sources, "de440", "de440_path")
    if gravity is None or eop is None:
        raise OdReceiptError("slr_precision requires gravity and earth-orientation sources")
    return gravity, eop, de440


def _precision_options(settings: Mapping[str, Any]):
    raw = settings.get("precision", {})
    if not isinstance(raw, Mapping):
        raise OdReceiptError("slr_precision precision must be a mapping")
    unknown = sorted(set(raw) - _PRECISION_OPTION_FIELDS)
    if unknown:
        raise OdReceiptError(f"unknown slr_precision precision option(s): {', '.join(unknown)}")
    from sim.pro_slr_od.precision_fit import PrecisionSlrFitOptions

    try:
        return PrecisionSlrFitOptions(**dict(raw))
    except (TypeError, ValueError) as exc:
        raise OdReceiptError(f"invalid slr_precision precision options: {exc}") from exc


def _precision_target_properties(settings: Mapping[str, Any]) -> dict[str, float] | None:
    value = settings.get("target_properties")
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != _PRECISION_TARGET_PROPERTIES:
        raise OdReceiptError("slr_precision target_properties must contain mass_kg, area_m2, and cr")
    result = {}
    for key, item in value.items():
        if type(item) not in (int, float) or not math.isfinite(float(item)) or float(item) <= 0.0:
            raise OdReceiptError("slr_precision target_properties must contain finite positive values")
        result[key] = float(item)
    return result


def _precision_initial_state(settings: Mapping[str, Any]) -> list[float] | None:
    value = settings.get("initial_state_eci_km_km_s")
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 6
        or any(type(item) not in (int, float) or not math.isfinite(float(item)) for item in value)
    ):
        raise OdReceiptError("slr_precision initial_state_eci_km_km_s must contain six finite values")
    return [float(item) for item in value]


def _precision_offsets(
    settings: Mapping[str, Any], sources: Mapping[str, Path]
) -> tuple[dict[str, float], str | None]:
    inline = settings.get("center_of_mass_offsets_km")
    source = _setting_source(settings, sources, "center_of_mass")
    if inline is not None and source is not None:
        raise OdReceiptError("specify one center_of_mass source or inline center_of_mass_offsets_km")
    digest = None
    if source is not None:
        payload, data = _read_json_bytes(source)
        digest = _digest_bytes(data)
        if isinstance(payload.get("offsets_km"), Mapping):
            inline = payload["offsets_km"]
        else:
            inline = payload
    if inline is None:
        return {}, None
    if not isinstance(inline, Mapping) or not inline:
        raise OdReceiptError("center_of_mass_offsets_km must be a non-empty mapping")
    result = {}
    for key, value in inline.items():
        if not isinstance(key, str) or not key.strip():
            raise OdReceiptError("center-of-mass station IDs must be non-empty strings")
        if type(value) not in (int, float) or not math.isfinite(float(value)):
            raise OdReceiptError("center-of-mass offsets must be finite numbers")
        result[key] = float(value)
    return result, digest


def _validate_precision_settings(settings: Mapping[str, Any], sources: Mapping[str, Path], source: Path) -> None:
    unknown = sorted(set(settings) - _PRECISION_SLR_FIELDS)
    if unknown:
        raise OdReceiptError(f"unknown slr_precision setting(s): {', '.join(unknown)}")
    _precision_resources(settings, sources)
    _precision_options(settings)
    _precision_target_properties(settings)
    _precision_initial_state(settings)
    _precision_offsets(settings, sources)
    problem = _load_slr_problem(source, settings)
    if problem.object_id not in {"LAGEOS-1", "LAGEOS-2", "LARES-1"}:
        raise OdReceiptError("slr_precision supports LAGEOS-1, LAGEOS-2 and LARES-1")
    if problem.object_id != "LAGEOS-1" and settings.get("target_properties") is None:
        raise OdReceiptError("slr_precision requires target_properties for LAGEOS-2 and LARES-1")


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate a standalone OD receipt request before invoking a solver.

    ``settings`` is the typed ``analysis.orbit_determination`` mapping with its
    ``method`` member removed.  ``sources`` must already contain resolved,
    regular paths; path resolution and data acquisition belong to the YAML
    authoring layer.
    """

    if not isinstance(method, str) or method not in METHODS:
        raise OdReceiptError(f"method must be one of {METHODS!r}")
    if not isinstance(settings, dict):
        raise OdReceiptError("settings must be a dictionary")
    if "method" in settings:
        raise OdReceiptError("settings must exclude orbit_determination.method")
    normalized = _normal_sources(sources)
    source = _source_for(method, settings, normalized)
    if method == "slr_precision":
        _validate_precision_settings(settings, normalized, source)
    if method == "slr_pooled":
        calibration = _calibration_source(settings, normalized)
        if calibration is None and not isinstance(settings.get("calibration"), Mapping):
            raise OdReceiptError("slr_pooled requires a frozen calibration source or inline calibration")
        degree = settings.get("degree", 8)
        if type(degree) is not int or degree not in (8, 20):
            raise OdReceiptError("slr_pooled degree must be integer 8 or 20")
        target_properties = settings.get("target_properties")
        if target_properties is not None and (
            not isinstance(target_properties, Mapping)
            or set(target_properties) != {"mass_kg", "area_m2", "cr"}
            or any(
                type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) <= 0.0
                for value in target_properties.values()
            )
        ):
            raise OdReceiptError("target_properties must contain positive mass_kg, area_m2, and cr")
        if target_properties is None and source.suffix.lower() == ".json":
            payload = _read_json(source)
            nested = payload.get("problem")
            if isinstance(nested, Mapping):
                payload = dict(nested)
            if str(payload.get("object_id", "")) in {"LAGEOS-2", "LARES-1"}:
                raise OdReceiptError("slr_pooled requires target_properties for LAGEOS-2 and LARES-1")
        for role in ("gravity", "earth_orientation", "eop"):
            explicit = _setting_source(settings, normalized, role)
            if role == "eop":
                explicit = explicit or _setting_source(settings, normalized, "earth_orientation")
            # A fully materialized problem may carry an accepted analytic
            # resource policy.  Otherwise pooled replay must bind both files.
            if explicit is None and role in {"gravity", "earth_orientation"}:
                raise OdReceiptError(f"slr_pooled requires a {role} source")
    schema = _peek_schema(source)
    if method == "radiometric" and schema not in {"", "text", _CONTINUOUS_SCHEMA}:
        # A public/pro reduced packet deliberately cannot claim raw radio
        # semantics.  Let specialized_tracking handle those schemas instead.
        raise OdReceiptError("radiometric requires an oel.tracking_od_continuous.v1 source")
    if (
        method in {"slr", "slr_precision"}
        and source.suffix.lower() == ".json"
        and schema
        not in {
            "",
            _SLR_PROBLEM_SCHEMA,
        }
    ):
        raise OdReceiptError(f"{method} JSON source must be an oel.pro_slr_od_problem.v1 problem")


def _problem_mapping_from_slr(source: Path, settings: Mapping[str, Any]) -> dict[str, Any]:
    if source.suffix.lower() == ".json":
        payload = _read_json(source)
        nested = payload.get("problem")
        if isinstance(nested, Mapping):
            payload = dict(nested)
        if payload.get("schema_version") == _SLR_PROBLEM_SCHEMA:
            return payload
    # Direct CRD/NP2 input is admitted only with the typed metadata needed by
    # the existing Pro SLR owner.  No defaults are invented for station sites
    # or a seed orbit.
    allowed = {
        "schema_version",
        "name",
        "object_id",
        "station_catalog",
        "measurement",
        "template_tle",
        "windows",
        "batch",
        "sequential",
        "crd_source_name",
        "crd_sha256",
        "crd_text",
        "crd_path",
    }
    mapping = {key: value for key, value in settings.items() if key in allowed}
    mapping.setdefault("schema_version", _SLR_PROBLEM_SCHEMA)
    mapping.setdefault("name", "standalone_slr_od")
    mapping.setdefault("object_id", str(settings.get("object", "target")))
    mapping["crd_path"] = str(source)
    mapping.pop("crd_text", None)
    return mapping


def _load_slr_problem(source: Path, settings: Mapping[str, Any]):
    from sim.pro_slr_od.core import ProSlrOdProblem

    mapping = _problem_mapping_from_slr(source, settings)
    try:
        return ProSlrOdProblem.from_mapping(mapping, base_dir=source.parent)
    except Exception as exc:
        raise OdReceiptError(f"invalid SLR problem: {exc}") from exc


def _load_calibration(source: Path | None, settings: Mapping[str, Any]):
    from sim.pro_slr_od.covariance_calibration import SlrPooledCovariance

    if source is not None:
        payload = _read_json(source)
    else:
        payload = settings.get("calibration")
    try:
        return SlrPooledCovariance.from_mapping(payload)
    except Exception as exc:
        raise OdReceiptError(f"invalid pooled SLR calibration: {exc}") from exc


def _slr_resources(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> tuple[Path, Path]:
    gravity = _setting_source(settings, sources, "gravity", "gravity_path")
    eop = _setting_source(settings, sources, "earth_orientation", "earth_orientation_path", "eop", "eop_path")
    if gravity is None or eop is None:
        raise OdReceiptError("pooled SLR requires gravity and earth-orientation sources")
    return gravity, eop


def _load_problem_json(source: Path) -> dict[str, Any]:
    payload = _read_json(source)
    nested = payload.get("problem")
    return dict(nested) if isinstance(nested, Mapping) else payload


def _resolve_tracking_inputs(
    settings: Mapping[str, Any], sources: Mapping[str, Path], source: Path, payload: Mapping[str, Any]
) -> tuple[Path | None, Path | None]:
    """Find the separate TDM and public problem files for the TDM adapter."""

    schema = _schema(payload)
    if schema == _PUBLIC_TRACKING_SCHEMA:
        problem = source
        tdm = _setting_source(settings, sources, "tdm", "tracking", "observations")
        if tdm == problem:
            tdm = None
        if tdm is None:
            tdm = _source_by_suffix(sources, (".tdm", ".kvn"))
        return tdm, problem
    if schema == "text":
        problem = _setting_source(settings, sources, "problem", "tracking_problem")
        if problem is None:
            problem = _source_by_suffix(sources, (".json",))
        return source, problem
    return None, source


def _run_slr(
    method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    problem_source = _source_for(method, settings, sources)
    problem = _load_slr_problem(problem_source, settings)
    if method == "slr":
        from sim.pro_slr_od.core import run_pro_slr_od

        solver = run_pro_slr_od(problem, output / "solver")
        return solver, {"mode": "none", "learned": False}
    if method == "slr_precision":
        from sim.pro_slr_od.precision_fit import (
            fit_precision_slr_gls,
            prepare_precision_rows,
            write_precision_fit,
        )

        gravity, eop, de440 = _precision_resources(settings, sources)
        options = _precision_options(settings)
        offsets, offset_sha = _precision_offsets(settings, sources)
        resources = output / "solver" / "precision_resources"
        resources.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(gravity, resources / "gravity.txt")
        shutil.copyfile(eop, resources / "earth_orientation.txt")
        rows, policy = prepare_precision_rows(
            problem,
            eop_path=eop,
            de440_path=de440,
            options=options,
            center_of_mass_offsets_km=offsets or None,
            source_sha256=offset_sha,
        )
        solver = fit_precision_slr_gls(
            problem,
            rows=rows,
            resources_dir=resources,
            options=options,
            initial_state_eci_km_km_s=_precision_initial_state(settings),
            target_properties=_precision_target_properties(settings),
        )
        fit_path = write_precision_fit(solver, output / "precision_fit")
        solver = dict(solver)
        solver["precision_rows_policy"] = policy
        solver["precision_fit_path"] = str(fit_path)
        solver["resources"] = {
            "gravity_sha256": _digest_bytes(gravity.read_bytes()),
            "earth_orientation_sha256": _digest_bytes(eop.read_bytes()),
            "de440_sha256": None if de440 is None else _digest_bytes(de440.read_bytes()),
        }
        return solver, {
            "mode": "precision_slr_gls",
            "learned": False,
            "schema": solver.get("schema"),
            "policy": options.identity(),
        }
    calibration_source = _calibration_source(settings, sources)
    calibration = _load_calibration(calibration_source, settings)
    gravity, eop = _slr_resources(settings, sources)
    from sim.pro_slr_od.pooled_forecast import run_pooled_slr_forecast

    solver = run_pooled_slr_forecast(
        problem,
        calibration,
        output / "solver",
        gravity_path=gravity,
        earth_orientation_path=eop,
        degree=int(settings.get("degree", 8)),
        target_properties=settings.get("target_properties"),
    )
    return solver, {
        "mode": "apply_frozen",
        "learned": False,
        "schema": calibration.schema,
        "application": calibration.application,
        "digest": calibration.digest,
        "component_scales": calibration.component_scales,
        "training_days": list(calibration.training_days),
        "training_sha256": calibration.training_sha256,
        "policy": calibration.policy,
    }


def _run_tracking(
    method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output: Path
) -> dict[str, Any]:
    source = _source_for(method, settings, sources)
    if source.suffix.lower() in {".tdm", ".kvn"}:
        payload: dict[str, Any] = {}
        schema = "text"
    else:
        payload = _load_problem_json(source)
        schema = _schema(payload)
    if method == "radiometric":
        rows = payload.get("measurements", [])
        if not isinstance(rows, list) or not any(
            isinstance(row, Mapping) and row.get("kind") == "radio" for row in rows
        ):
            raise OdReceiptError("radiometric source must contain at least one native radio observation")
    if schema == _CONTINUOUS_SCHEMA:
        from sim.pro_tracking_od.continuous import run_continuous_tracking_od, validate_problem

        try:
            validate_problem(payload)
            return run_continuous_tracking_od(payload, output / "solver")
        except Exception as exc:
            raise OdReceiptError(f"continuous tracking solver failed: {exc}") from exc
    if method == "radiometric":
        raise OdReceiptError("radiometric requires an oel.tracking_od_continuous.v1 problem")
    if schema == _PRO_TRACKING_SCHEMA:
        from sim.pro_tracking_od.core import ProTrackingOdProblem, run_pro_tracking_od

        try:
            problem = ProTrackingOdProblem.from_mapping(payload)
            return run_pro_tracking_od(problem, output / "solver")
        except Exception as exc:
            raise OdReceiptError(f"Pro tracking solver failed: {exc}") from exc
    if schema == _PUBLIC_TRACKING_SCHEMA or schema == "text":
        tdm, problem_source = _resolve_tracking_inputs(settings, sources, source, payload)
        if tdm is None or problem_source is None:
            raise OdReceiptError("specialized_tracking TDM requires both a TDM source and a problem source")
        from sim.analysis.tracking_od import TrackingOdProblem, assess_tdm_orbit_determination
        from sim.interchange.ccsds_tdm import read_tdm_kvn

        try:
            problem_payload = _load_problem_json(problem_source)
            problem = TrackingOdProblem.from_mapping(problem_payload)
            return assess_tdm_orbit_determination(read_tdm_kvn(tdm), problem, output_dir=output / "solver")
        except Exception as exc:
            raise OdReceiptError(f"reduced tracking solver failed: {exc}") from exc
    raise OdReceiptError(f"unsupported tracking source schema {schema!r}")


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                row: dict[str, Any] = {}
                for key, value in raw.items():
                    if value is None or value == "":
                        row[key] = value
                    else:
                        try:
                            row[key] = float(value)
                        except (TypeError, ValueError):
                            row[key] = value
                rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OdReceiptError(f"could not read solver residual ledger {path}: {exc}") from exc
    return rows


def _find_artifact(root: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
    for name in names:
        found = sorted(root.rglob(name))
        if found:
            return found[0]
    return None


def _residual_row(row: Mapping[str, Any], partition: str | None = None) -> dict[str, Any]:
    result = {str(key): _jsonable(value) for key, value in row.items()}
    if partition is not None:
        result.setdefault("partition", partition)
    if "residual" not in result:
        if "innovation" in result:
            result["residual"] = result["innovation"]
        elif "residual_m" in result:
            result["residual"] = result["residual_m"]
        elif "residual_km" in result:
            result["residual"] = result["residual_km"]
    return result


def _slr_evidence(
    solver: Mapping[str, Any], output: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    residual_path = _find_artifact(output / "solver", ("slr_normal_point_residuals.csv",))
    residuals = [_residual_row(row) for row in _read_csv_rows(residual_path)] if residual_path else []
    holdout = solver.get("holdout_predictions", [])
    if not isinstance(holdout, list):
        holdout = []
    summary = solver.get("batch_summary", {})
    nested_solver = summary.get("solver", {}) if isinstance(summary, Mapping) else {}
    covariance = nested_solver.get("parameter_covariance_native") if isinstance(nested_solver, Mapping) else None
    ordering = nested_solver.get("parameter_order", []) if isinstance(nested_solver, Mapping) else []
    return (
        residuals,
        {
            "matrix": _jsonable(covariance) if covariance is not None else [],
            "ordering": _jsonable(ordering),
            "units": "native solver parameter units",
            "basis": "OGP mean-element parameter coordinates",
            "epoch": summary.get("state_epoch_jd_utc") if isinstance(summary, Mapping) else None,
        },
        [_residual_row(row, "holdout") for row in holdout if isinstance(row, Mapping)],
    )


def _pooled_evidence(solver: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    forecast = solver.get("forecast", {})
    score = solver.get("score", {})
    ids = score.get("sample_ids", score.get("holdout_measurement_ids", [])) if isinstance(score, Mapping) else []
    z = score.get("marginal_z", []) if isinstance(score, Mapping) else []
    white = score.get("whitened_innovations", []) if isinstance(score, Mapping) else []
    residuals = []
    for index, identifier in enumerate(ids if isinstance(ids, list) else []):
        residuals.append(
            {
                "measurement_id": str(identifier),
                "partition": "holdout",
                "normalized_residual": float(z[index]) if index < len(z) else None,
                "whitened_residual": float(white[index]) if index < len(white) else None,
            }
        )
    covariance = forecast.get("covariance_km2", []) if isinstance(forecast, Mapping) else []
    ordering = [str(item) for item in ids] if isinstance(ids, list) else []
    holdout = [dict(row) for row in residuals]
    return (
        residuals,
        {
            "matrix": _jsonable(covariance),
            "ordering": ordering,
            "units": "km^2",
            "basis": "joint conditional GLS measurement covariance",
            "joint": bool(forecast.get("joint_covariance", False)) if isinstance(forecast, Mapping) else False,
        },
        holdout,
    )


def _precision_evidence(solver: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Normalize the precision GLS holdout score into the review ledger."""

    score = solver.get("score", {})
    ids = score.get("sample_ids", score.get("holdout_measurement_ids", [])) if isinstance(score, Mapping) else []
    z = score.get("marginal_z", []) if isinstance(score, Mapping) else []
    white = score.get("whitened_innovations", []) if isinstance(score, Mapping) else []
    residuals = []
    for index, identifier in enumerate(ids if isinstance(ids, list) else []):
        residuals.append(
            {
                "measurement_id": str(identifier),
                "partition": "holdout",
                "normalized_residual": float(z[index]) if index < len(z) else None,
                "whitened_residual": float(white[index]) if index < len(white) else None,
            }
        )
    holdout = [dict(row) for row in residuals]
    return (
        residuals,
        {
            "matrix": _jsonable(solver.get("covariance_km2", [])),
            "ordering": [str(item) for item in ids] if isinstance(ids, list) else [],
            "units": "km^2",
            "basis": "precision SLR conditional GLS measurement covariance",
            "joint": True,
        },
        holdout,
    )


def _tracking_evidence(solver: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    residuals: list[dict[str, Any]] = []
    evidence = solver.get("measurement_evidence", {})
    if isinstance(evidence, Mapping):
        for partition, values in evidence.items():
            if not isinstance(values, list):
                continue
            for value in values:
                if isinstance(value, Mapping):
                    residuals.append(_residual_row(value, str(partition)))
    holdout_raw = solver.get("holdout", solver.get("holdout_predictions", []))
    holdout = (
        [_residual_row(value, "holdout") for value in holdout_raw if isinstance(value, Mapping)]
        if isinstance(holdout_raw, list)
        else []
    )
    if not residuals:
        residuals = list(holdout)
    matrix: Any = None
    ordering: list[str] = []
    series: list[Any] = []
    records = solver.get("records", [])
    if isinstance(records, list):
        for record in records:
            if isinstance(record, Mapping) and record.get("filtered_covariance") is not None:
                series.append(record["filtered_covariance"])
                ordering = ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
        if series:
            matrix = series[-1]
    if matrix is None:
        for row in holdout:
            for key in ("covariance_eci_km_km_s", "covariance"):
                if isinstance(row.get(key), list):
                    matrix = row[key]
                    ordering = ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
                    break
            if matrix is not None:
                break
    covariance = {
        "matrix": _jsonable(matrix) if matrix is not None else [],
        "ordering": ordering,
        "units": ["km"] * 3 + ["km/s"] * 3,
        "basis": "declared estimator state frame",
    }
    if series:
        covariance["series"] = _jsonable(series)
    return residuals, covariance, holdout


def _result_evidence(
    method: str, solver: Mapping[str, Any], output: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    if method == "slr":
        return _slr_evidence(solver, output)
    if method == "slr_precision":
        return _precision_evidence(solver)
    if method == "slr_pooled":
        return _pooled_evidence(solver)
    return _tracking_evidence(solver)


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict:
    """Execute one frozen standalone OD method and write its portable receipt."""

    validate(method, settings, sources)
    normalized = _normal_sources(sources)
    destination = Path(output_dir).expanduser().absolute()
    if destination.is_symlink() or destination.exists() and not destination.is_dir():
        raise OdReceiptError("output_dir must be a directory and must not be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise OdReceiptError("output_dir must be empty before an OD receipt run")
    try:
        if method in {"slr", "slr_precision", "slr_pooled"}:
            solver, calibration = _run_slr(method, settings, normalized, destination)
        else:
            solver = _run_tracking(method, settings, normalized, destination)
            calibration = {"mode": "none", "learned": False}
        solver = _jsonable(solver)
        residuals, covariance, holdout = _result_evidence(method, solver, destination)
        receipt = {
            "schema": SCHEMA,
            "status": "complete",
            "method": method,
            "settings_sha256": _digest_mapping(settings),
            "sources": {key: _source_receipt(path) for key, path in sorted(normalized.items())},
            "solver_result": solver,
            "residuals": residuals,
            "covariance": covariance,
            "holdout": holdout,
            "forecasts": holdout,
            "calibration": calibration,
            "scientific_evidence": {
                "fit_observation_count": sum(
                    1 for row in residuals if row.get("partition") in {"fit", "prior", "development"}
                ),
                "holdout_observation_count": len(holdout),
                "residual_definition": "observed minus computed where supplied by the solver; SLR solver records retain computed minus observed for compatibility",
                "covariance_definition": covariance.get("basis", "solver-declared covariance"),
                "future_data_used_in_fit": False,
                "claim_boundary": "repeatable solver evidence; not an operational or geodetic qualification claim",
            },
        }
        receipt = _jsonable(receipt)
        receipt_path = destination / "od_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return {**receipt, "receipt_path": str(receipt_path)}
    except Exception:
        # Preserve a failed run's directory only when it contains a useful
        # solver diagnostic.  Remove a completely empty staging root so a
        # caller can retry without an ambiguous partial receipt.
        if destination.exists() and not any(destination.iterdir()):
            shutil.rmtree(destination, ignore_errors=True)
        raise


__all__ = ["METHODS", "SCHEMA", "OdReceiptError", "run", "validate"]

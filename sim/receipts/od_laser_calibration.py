"""YAML/receipt adapter for the opt-in SLR forecast covariance layer.

The adapter is intentionally separate from :mod:`sim.receipts.od_laser`.
``od_laser`` owns a dated SLR fit or pooled physical forecast; this module
owns the empirical forecast-law boundary that is trained on one dated packet
and applied to later dated blocks.  It never fits on the confirmation packet.

The supported standalone method is ``slr_forecast_calibration``.  Its
``operation`` selects one of four explicit actions:

``fit``
    fit a frozen calibration from ``training_source``;
``apply``
    apply ``calibration_source`` to ``confirmation_source`` and score it;
``score``
    score a confirmation packet, optionally with a calibration;
``fit_apply``
    fit on the training packet, apply to the confirmation packet, and return
    the auditable quality report in one receipt.

Sources are JSON files containing a ``blocks`` list.  A block carries the
``day``, ``difference_m``, ``sample_ids`` and ``covariance_m2`` fields owned
by :mod:`sim.pro_slr_od.forecast_calibration`; LARES blocks also carry the
six ``components_m2`` matrices.  The receipt stores source digests and the
frozen calibration, not a private validation packet.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from sim.pro_slr_od.forecast_calibration import (
    LARES_COMPONENTS,
    LARES_SCHEMA,
    SESSION_COMPONENTS,
    SESSION_SCHEMA,
    SlrForecastCalibrationError,
    apply_forecast_calibration,
    fit_lares_forecast_calibration,
    fit_slr_session_calibration,
    score_forecast_calibration,
)

METHODS = ("slr_forecast_calibration",)
SCHEMA = "oel.receipt.od_laser_calibration.v1"
OPERATIONS = ("fit", "apply", "score", "fit_apply")
POLICIES = ("session", "lares")
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_SETTING_FIELDS = {
    "operation",
    "policy",
    "spacecraft",
    "training_source",
    "confirmation_source",
    "calibration_source",
    "training_days",
    "min_blocks",
    "seed",
}


class LaserCalibrationReceiptError(ValueError):
    """Raised when an SLR forecast-calibration receipt is invalid."""


def _digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonable(value: Any) -> Any:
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
        raise LaserCalibrationReceiptError("calibration evidence contains a non-finite number")
    return value


def _normal_sources(sources: Mapping[str, Path]) -> dict[str, Path]:
    if not isinstance(sources, Mapping) or not sources:
        raise LaserCalibrationReceiptError("sources must be a non-empty mapping")
    normalized: dict[str, Path] = {}
    for key, raw in sources.items():
        if not isinstance(key, str) or not key.strip():
            raise LaserCalibrationReceiptError("source IDs must be non-empty strings")
        if not isinstance(raw, Path):
            raise LaserCalibrationReceiptError(f"sources[{key!r}] must be a pathlib.Path")
        path = raw.expanduser().absolute()
        if path.is_symlink() or not path.is_file():
            raise LaserCalibrationReceiptError(f"source {key!r} is not a regular file: {path}")
        normalized[key] = path
    return normalized


def _source(settings: Mapping[str, Any], sources: Mapping[str, Path], field: str, *, required: bool) -> Path | None:
    value = settings.get(field)
    if value is None:
        if required:
            raise LaserCalibrationReceiptError(f"{field} is required")
        return None
    if not isinstance(value, str) or value not in sources:
        raise LaserCalibrationReceiptError(f"{field} must name a declared data source")
    return sources[value]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
        if not data or len(data) > _MAX_SOURCE_BYTES:
            raise LaserCalibrationReceiptError(f"source {path} is empty or exceeds {_MAX_SOURCE_BYTES} bytes")
        value = json.loads(data.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, LaserCalibrationReceiptError):
            raise
        raise LaserCalibrationReceiptError(f"source {path} is not finite JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise LaserCalibrationReceiptError(f"source {path} must contain an object")
    return dict(value)


def _packet(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    payload = value.get("packet") if isinstance(value.get("packet"), Mapping) else value
    if not isinstance(payload, Mapping):
        raise LaserCalibrationReceiptError(f"{field} must contain an object")
    packet = dict(payload)
    blocks = packet.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise LaserCalibrationReceiptError(f"{field} must contain a non-empty blocks list")
    block_days = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise LaserCalibrationReceiptError(f"{field}.blocks must contain objects")
        day = block.get("day")
        if not isinstance(day, str):
            raise LaserCalibrationReceiptError(f"{field}.blocks require ISO day values")
        try:
            canonical = date.fromisoformat(day).isoformat()
        except ValueError as exc:
            raise LaserCalibrationReceiptError(f"{field}.blocks require ISO day values") from exc
        if canonical != day:
            raise LaserCalibrationReceiptError(f"{field}.blocks days must be canonical ISO dates")
        block_days.append(day)
    if block_days != sorted(block_days) or len(set(block_days)) != len(block_days):
        raise LaserCalibrationReceiptError(f"{field}.blocks must be ordered by unique day")
    if "scheduled_days" not in packet:
        packet["scheduled_days"] = block_days
    else:
        scheduled = packet["scheduled_days"]
        if not isinstance(scheduled, list) or not scheduled:
            raise LaserCalibrationReceiptError(f"{field}.scheduled_days must be a non-empty date list")
        try:
            canonical = [date.fromisoformat(day).isoformat() for day in scheduled]
        except (TypeError, ValueError) as exc:
            raise LaserCalibrationReceiptError(f"{field}.scheduled_days must contain ISO dates") from exc
        if canonical != scheduled or scheduled != sorted(scheduled) or len(set(scheduled)) != len(scheduled):
            raise LaserCalibrationReceiptError(f"{field}.scheduled_days must be ordered, canonical and unique")
        if any(day not in scheduled for day in block_days):
            raise LaserCalibrationReceiptError(f"{field}.scheduled_days must contain every scored block day")
    return packet


def _calibration(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    payload = value.get("calibration") if isinstance(value.get("calibration"), Mapping) else value
    if not isinstance(payload, Mapping):
        raise LaserCalibrationReceiptError(f"{field} must contain a calibration object")
    return dict(payload)


def _settings(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    if method not in METHODS:
        raise LaserCalibrationReceiptError(f"method must be {METHODS[0]!r}")
    if not isinstance(settings, Mapping):
        raise LaserCalibrationReceiptError("settings must be a mapping")
    if "method" in settings:
        raise LaserCalibrationReceiptError("settings must exclude orbit_determination.method")
    unknown = sorted(set(settings) - _SETTING_FIELDS)
    if unknown:
        raise LaserCalibrationReceiptError(f"unknown calibration setting(s): {', '.join(unknown)}")
    operation = settings.get("operation", "fit_apply")
    if operation not in OPERATIONS:
        raise LaserCalibrationReceiptError(f"operation must be one of {OPERATIONS!r}")
    policy = settings.get("policy", "session")
    if policy not in POLICIES:
        raise LaserCalibrationReceiptError(f"policy must be one of {POLICIES!r}")
    spacecraft = settings.get("spacecraft")
    if spacecraft is not None and (not isinstance(spacecraft, str) or not spacecraft.strip()):
        raise LaserCalibrationReceiptError("spacecraft must be a non-empty string")
    if operation in {"fit", "fit_apply"}:
        _source(settings, sources, "training_source", required=True)
    if operation in {"apply", "score", "fit_apply"}:
        _source(settings, sources, "confirmation_source", required=True)
    if operation in {"apply", "score"}:
        _source(settings, sources, "calibration_source", required=(operation == "apply" or policy == "lares"))
    if operation == "score" and policy == "lares" and "calibration_source" not in settings:
        raise LaserCalibrationReceiptError("LARES score requires calibration_source")
    if "training_days" in settings:
        days = settings["training_days"]
        if not isinstance(days, list) or not days or any(not isinstance(day, str) for day in days):
            raise LaserCalibrationReceiptError("training_days must be a non-empty list of ISO dates")
        try:
            canonical = [date.fromisoformat(day).isoformat() for day in days]
        except ValueError as exc:
            raise LaserCalibrationReceiptError("training_days must contain ISO dates") from exc
        if canonical != days or len(set(days)) != len(days):
            raise LaserCalibrationReceiptError("training_days must be canonical and unique")
    min_blocks = settings.get("min_blocks", 10)
    if isinstance(min_blocks, bool) or not isinstance(min_blocks, int) or min_blocks < 1:
        raise LaserCalibrationReceiptError("min_blocks must be a positive integer")
    if "seed" in settings:
        seed = settings["seed"]
        expected = len(LARES_COMPONENTS if policy == "lares" else SESSION_COMPONENTS)
        if (
            not isinstance(seed, list)
            or len(seed) != expected
            or any(
                isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item <= 0
                for item in seed
            )
        ):
            raise LaserCalibrationReceiptError(f"seed must contain {expected} positive finite values")
    return dict(settings, operation=operation, policy=policy)


def validate(method: str, settings: dict[str, Any], sources: dict[str, Path]) -> None:
    """Validate calibration settings and every referenced JSON packet."""

    normalized = _normal_sources(sources)
    normalized_settings = _settings(method, settings, normalized)
    for field in ("training_source", "confirmation_source", "calibration_source"):
        source = _source(normalized_settings, normalized, field, required=False)
        if source is None:
            continue
        value = _read_json(source)
        if field == "calibration_source":
            _calibration(value, field)
        else:
            _packet(value, field)


def _resolve_settings(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    return _settings("slr_forecast_calibration", settings, sources)


def _load_packet(settings: Mapping[str, Any], sources: Mapping[str, Path], field: str) -> dict[str, Any]:
    path = _source(settings, sources, field, required=True)
    assert path is not None
    return _packet(_read_json(path), field)


def _load_calibration(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    path = _source(settings, sources, "calibration_source", required=True)
    assert path is not None
    return _calibration(_read_json(path), "calibration_source")


def _fit(settings: Mapping[str, Any], training: Mapping[str, Any]):
    policy = settings["policy"]
    blocks = training["blocks"]
    kwargs: dict[str, Any] = {
        "spacecraft": str(settings.get("spacecraft") or training.get("spacecraft") or ""),
        "training_days": settings.get("training_days"),
        "min_blocks": settings.get("min_blocks", 10),
    }
    if "seed" in settings:
        kwargs["seed"] = settings["seed"]
    if not kwargs["spacecraft"]:
        raise LaserCalibrationReceiptError("fit requires spacecraft in settings or training packet")
    try:
        return (
            fit_lares_forecast_calibration(blocks, **kwargs)
            if policy == "lares"
            else fit_slr_session_calibration(blocks, **kwargs)
        )
    except (SlrForecastCalibrationError, TypeError, ValueError) as exc:
        raise LaserCalibrationReceiptError(f"forecast calibration fit failed: {exc}") from exc


def _source_receipts(sources: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    result = {}
    for key, path in sorted(sources.items()):
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise LaserCalibrationReceiptError(f"could not read source {path}: {exc}") from exc
        if not data or len(data) > _MAX_SOURCE_BYTES:
            raise LaserCalibrationReceiptError(f"source {path} is empty or exceeds {_MAX_SOURCE_BYTES} bytes")
        result[key] = {"path": str(path), "bytes": len(data), "sha256": _digest_bytes(data)}
    return result


def _write_forecast_artifact(destination: Path, packet: Mapping[str, Any]) -> dict[str, Any]:
    """Write the applied packet separately from the compact receipt."""

    data = json.dumps(_jsonable(packet), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    path = destination / "forecast_packet.json"
    path.write_bytes(data)
    return {"path": path.name, "bytes": len(data), "sha256": _digest_bytes(data)}


def run(method: str, settings: dict[str, Any], sources: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    """Run a frozen calibration action and write a portable quality receipt."""

    normalized = _normal_sources(sources)
    validate(method, settings, normalized)
    resolved = _resolve_settings(settings, normalized)
    destination = Path(output_dir).expanduser().absolute()
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise LaserCalibrationReceiptError("output_dir must be a directory and must not be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise LaserCalibrationReceiptError("output_dir must be empty before a calibration receipt run")

    operation = resolved["operation"]
    training = _load_packet(resolved, normalized, "training_source") if operation in {"fit", "fit_apply"} else None
    confirmation = (
        _load_packet(resolved, normalized, "confirmation_source")
        if operation in {"apply", "score", "fit_apply"}
        else None
    )
    model = _fit(resolved, training) if training is not None else None
    if model is None and operation in {"apply", "score"} and "calibration_source" in resolved:
        from sim.pro_slr_od.forecast_calibration import (
            LareSForecastCalibration,
            SlrSessionForecastCalibration,
        )

        mapping = _load_calibration(resolved, normalized)
        try:
            expected_schema = LARES_SCHEMA if resolved["policy"] == "lares" else SESSION_SCHEMA
            if mapping.get("schema") != expected_schema:
                raise LaserCalibrationReceiptError(
                    f"calibration schema {mapping.get('schema')!r} does not match policy {resolved['policy']!r}"
                )
            model = (
                SlrSessionForecastCalibration.from_mapping(mapping)
                if mapping.get("schema") == SESSION_SCHEMA
                else LareSForecastCalibration.from_mapping(mapping)
            )
        except (SlrForecastCalibrationError, TypeError, ValueError) as exc:
            raise LaserCalibrationReceiptError(f"invalid calibration source: {exc}") from exc
    applied = None
    quality = None
    if confirmation is not None:
        try:
            applied = apply_forecast_calibration(confirmation, model) if model is not None else confirmation
            quality = score_forecast_calibration(confirmation, model)
        except (SlrForecastCalibrationError, TypeError, ValueError) as exc:
            raise LaserCalibrationReceiptError(f"forecast quality evaluation failed: {exc}") from exc
    if operation == "fit" and model is None:
        raise LaserCalibrationReceiptError("fit did not produce a calibration")
    forecast_artifact = None if applied is None else _write_forecast_artifact(destination, applied)
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "method": method,
        "operation": operation,
        "policy": resolved["policy"],
        "settings_sha256": _digest_bytes(
            json.dumps(_jsonable(resolved), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ),
        "sources": _source_receipts(normalized),
        "calibration": None if model is None else model.to_mapping(),
        "calibration_digest": None if model is None else model.digest,
        "forecast_artifact": forecast_artifact,
        "quality": None if quality is None else _jsonable(quality),
        # These compact sections are also the common workflow-quality surface
        # used by the OD receipt dispatcher.  The detailed per-block evidence
        # remains under ``quality``.
        "fit": {"count": 0 if training is None else len(training["blocks"])},
        "holdout": {
            "count": 0 if quality is None else int(quality["scored"]),
            "nis_per_dof": None if quality is None else float(quality["nis_per_dof"]),
        },
        "scientific_evidence": {
            "training_block_count": 0 if training is None else len(training["blocks"]),
            "confirmation_block_count": 0 if quality is None else int(quality["scored"]),
            "confirmation_scheduled_day_count": 0 if confirmation is None else len(confirmation["scheduled_days"]),
            "future_data_used_in_fit": False,
            "calibration_application": None if model is None else model.application,
            "claim_boundary": "descriptive range-forecast consistency; not independent six-state orbit qualification",
        },
    }
    receipt = _jsonable(receipt)
    path = destination / "od_laser_calibration_receipt.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {**receipt, "receipt_path": str(path)}


__all__ = ["METHODS", "OPERATIONS", "POLICIES", "SCHEMA", "LaserCalibrationReceiptError", "run", "validate"]

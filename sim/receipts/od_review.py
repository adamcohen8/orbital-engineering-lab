"""Write a standalone, queryable orbit-determination review receipt.

The OD adapters own the numerical work.  This module only validates and
records their JSON-ready scientific results in a stable SQLite review store.
It deliberately has no scenario-loading or propagation imports, so opening a
receipt cannot rerun an estimator or silently regenerate an input.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

OD_REVIEW_SCHEMA = "oel.od_review_store.v1"
WORKFLOW_MANIFEST_SCHEMA = "oel.od_workflow_manifest.v1"
SCHEMA_VERSION = "1.0"
COMPATIBILITY_POLICY = "stable_1_x_additive"

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_METHOD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_PATH_KEY_PARTS = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filename",
        "filenames",
        "directory",
        "directories",
        "dir",
        "output",
        "outputs",
        "root",
        "uri",
        "url",
        "locator",
        "locators",
        "location",
        "locations",
    }
)

_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "observations": ("observations", "observation_records", "od_observations"),
    "arcs": ("arcs", "arc_records", "od_arcs"),
    "solutions": ("solutions", "solution", "solution_records", "od_solutions", "estimates"),
    "parameters": ("parameters", "parameter_records", "estimated_parameters", "od_parameters"),
    "residuals": ("residuals", "residual_records", "od_residuals"),
    "covariance": ("covariance", "covariances", "covariance_records", "od_covariance"),
    "forecasts": ("forecasts", "forecast", "forecast_records", "od_forecasts"),
    "decisions": ("decisions", "decision_records", "od_decisions"),
    "omissions": ("omissions", "omission_records", "od_omissions"),
}

_TABLE_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "od_sources": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("source_id", "TEXT NOT NULL UNIQUE"),
        ("role", "TEXT"),
        ("kind", "TEXT"),
        ("format", "TEXT"),
        ("size_bytes", "INTEGER"),
        ("sha256", "TEXT NOT NULL"),
        ("description", "TEXT"),
        ("metadata_json", "TEXT NOT NULL"),
    ),
    "od_arcs": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("arc_id", "TEXT"),
        ("object_id", "TEXT"),
        ("partition", "TEXT"),
        ("start_time_s", "REAL"),
        ("end_time_s", "REAL"),
        ("start_epoch", "TEXT"),
        ("end_epoch", "TEXT"),
        ("source_id", "TEXT"),
        ("observation_count", "INTEGER"),
        ("status", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_observations": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("observation_id", "TEXT"),
        ("object_id", "TEXT"),
        ("arc_id", "TEXT"),
        ("source_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("partition", "TEXT"),
        ("station_id", "TEXT"),
        ("sensor_id", "TEXT"),
        ("measurement_type", "TEXT"),
        ("component", "TEXT"),
        ("observed", "REAL"),
        ("predicted", "REAL"),
        ("value", "REAL"),
        ("sigma", "REAL"),
        ("units", "TEXT"),
        ("frame", "TEXT"),
        ("accepted", "INTEGER"),
        ("decision", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_solutions": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("method", "TEXT"),
        ("solution_type", "TEXT"),
        ("partition", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("frame", "TEXT"),
        ("status", "TEXT"),
        ("state_json", "TEXT"),
        ("parameter_order_json", "TEXT"),
        ("covariance_id", "TEXT"),
        ("observation_count", "INTEGER"),
        ("fit_count", "INTEGER"),
        ("validation_count", "INTEGER"),
        ("holdout_count", "INTEGER"),
        ("residual_rms", "REAL"),
        ("normalized_rms", "REAL"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_parameters": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("parameter_name", "TEXT"),
        ("value", "REAL"),
        ("units", "TEXT"),
        ("sigma", "REAL"),
        ("lower_bound", "REAL"),
        ("upper_bound", "REAL"),
        ("status", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_residuals": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("residual_id", "TEXT"),
        ("observation_id", "TEXT"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("arc_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("partition", "TEXT"),
        ("component", "TEXT"),
        ("observed", "REAL"),
        ("predicted", "REAL"),
        ("residual", "REAL"),
        ("normalized_residual", "REAL"),
        ("innovation", "REAL"),
        ("innovation_sigma", "REAL"),
        ("units", "TEXT"),
        ("decision", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_covariance": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("covariance_id", "TEXT"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("frame", "TEXT"),
        ("basis", "TEXT"),
        ("units", "TEXT"),
        ("dimension", "INTEGER"),
        ("ordering_json", "TEXT"),
        ("matrix_json", "TEXT"),
        ("transformation_json", "TEXT"),
        ("condition_number", "REAL"),
        ("positive_semidefinite", "INTEGER"),
        ("status", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_forecasts": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("forecast_id", "TEXT"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("horizon_s", "REAL"),
        ("partition", "TEXT"),
        ("frame", "TEXT"),
        ("state_json", "TEXT"),
        ("covariance_id", "TEXT"),
        ("predicted_measurement", "REAL"),
        ("predicted_units", "TEXT"),
        ("reference_id", "TEXT"),
        ("status", "TEXT"),
        ("residual", "REAL"),
        ("normalized_residual", "REAL"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_decisions": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("decision_id", "TEXT"),
        ("observation_id", "TEXT"),
        ("solution_id", "TEXT"),
        ("object_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("decision", "TEXT"),
        ("status", "TEXT"),
        ("accepted", "INTEGER"),
        ("reason", "TEXT"),
        ("threshold", "REAL"),
        ("value", "REAL"),
        ("units", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
    "od_omissions": (
        ("row_index", "INTEGER PRIMARY KEY"),
        ("omission_id", "TEXT"),
        ("observation_id", "TEXT"),
        ("source_id", "TEXT"),
        ("object_id", "TEXT"),
        ("time_s", "REAL"),
        ("time_jd_utc", "REAL"),
        ("epoch", "TEXT"),
        ("kind", "TEXT"),
        ("reason", "TEXT"),
        ("status", "TEXT"),
        ("detail_json", "TEXT NOT NULL"),
    ),
}

_TABLE_ORDER = (
    "od_sources",
    "od_arcs",
    "od_observations",
    "od_solutions",
    "od_parameters",
    "od_residuals",
    "od_covariance",
    "od_forecasts",
    "od_decisions",
    "od_omissions",
)

_SECTION_TABLES = {
    "arcs": "od_arcs",
    "observations": "od_observations",
    "solutions": "od_solutions",
    "parameters": "od_parameters",
    "residuals": "od_residuals",
    "covariance": "od_covariance",
    "forecasts": "od_forecasts",
    "decisions": "od_decisions",
    "omissions": "od_omissions",
}

_REVIEW_QUERIES = (
    {
        "name": "od_observations",
        "description": "OD observations and fit/validation/holdout partition decisions.",
        "sql": "SELECT * FROM od_observations ORDER BY time_s, observation_id, row_index",
    },
    {
        "name": "od_solutions",
        "description": "Issued OD solutions, state estimates, counts, and quality summaries.",
        "sql": "SELECT * FROM od_solutions ORDER BY epoch, solution_id, row_index",
    },
    {
        "name": "od_residuals",
        "description": "Observed-minus-predicted residuals and normalized innovations.",
        "sql": "SELECT * FROM od_residuals ORDER BY time_s, observation_id, component, row_index",
    },
    {
        "name": "od_covariance",
        "description": "Full covariance matrices with ordering, basis, epoch, and conditioning.",
        "sql": "SELECT * FROM od_covariance ORDER BY epoch, covariance_id, row_index",
    },
    {
        "name": "od_forecasts",
        "description": "Forecast states, uncertainty references, and holdout metrics.",
        "sql": "SELECT * FROM od_forecasts ORDER BY horizon_s, epoch, forecast_id, row_index",
    },
    {
        "name": "od_decisions",
        "description": "Accepted, rejected, withheld, and review-required OD decisions.",
        "sql": "SELECT * FROM od_decisions ORDER BY time_s, decision_id, row_index",
    },
    {
        "name": "od_omissions",
        "description": "Unavailable, excluded, failed, or otherwise omitted evidence.",
        "sql": "SELECT * FROM od_omissions ORDER BY time_s, source_id, omission_id, row_index",
    },
    {
        "name": "od_sources",
        "description": "Logical OD source identities and immutable content hashes.",
        "sql": "SELECT * FROM od_sources ORDER BY source_id",
    },
)


def _canonical_json(value: Any) -> str:
    """Encode one JSON-ready value with a stable, finite-number policy."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("OD receipt values must be JSON-ready finite data") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _is_path_key(key: str) -> bool:
    parts = [part for part in re.split(r"[_:\-.]", key.casefold()) if part]
    return bool(set(parts) & _PATH_KEY_PARTS)


def _looks_like_path(value: str) -> bool:
    return value.startswith(("/", "\\", "~/", "./", "../")) or "://" in value or "\\" in value


def _validate_manifest_tree(value: Any, *, key: str = "manifest") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError("OD receipt manifest keys must be non-empty strings")
            if _is_path_key(raw_key):
                raise ValueError(f"OD receipt manifest may not contain path field {raw_key!r}")
            _validate_manifest_tree(child, key=raw_key)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            _validate_manifest_tree(child, key=key)
        return
    if isinstance(value, str):
        if "\x00" in value or _looks_like_path(value) and key.casefold() in _PATH_KEY_PARTS:
            raise ValueError("OD receipt manifest may not contain filesystem paths")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("OD receipt manifest may not contain NaN or infinite values")
    if value is not None and not isinstance(value, (bool, int, float)):
        raise ValueError(f"Unsupported OD receipt manifest value at {key!r}")


def _source_records(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_sources: Any = None
    for key in ("sources", "data_sources", "input_manifest"):
        if key in manifest:
            raw_sources = manifest[key]
            break
    if raw_sources is None and any(key in manifest for key in ("source_id", "logical_id")):
        raw_sources = [dict(manifest)]
    if isinstance(raw_sources, Mapping):
        source_items = []
        for source_id, value in raw_sources.items():
            if isinstance(value, Mapping):
                source_items.append({"source_id": str(source_id), **dict(value)})
            else:
                source_items.append({"source_id": str(source_id), "sha256": value})
    elif isinstance(raw_sources, Sequence) and not isinstance(raw_sources, (str, bytes, bytearray)):
        source_items = list(raw_sources)
    else:
        source_items = []
    if not source_items:
        raise ValueError("OD receipt manifest must bind at least one logical source")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(source_items):
        if not isinstance(value, Mapping):
            raise ValueError(f"OD receipt source {index} must be an object")
        source = dict(value)
        source_id = next(
            (source.get(name) for name in ("source_id", "logical_id", "id", "name") if source.get(name) is not None),
            None,
        )
        digest = next(
            (
                source.get(name)
                for name in ("sha256", "source_sha256", "immutable_sha256", "content_sha256", "hash")
                if source.get(name) is not None
            ),
            None,
        )
        if not isinstance(source_id, str) or not source_id.strip() or _looks_like_path(source_id):
            raise ValueError(f"OD receipt source {index} needs a logical non-path source_id")
        source_id = source_id.strip()
        if source_id in seen:
            raise ValueError(f"OD receipt source id is repeated: {source_id}")
        if not isinstance(digest, str) or _DIGEST_RE.fullmatch(digest) is None:
            raise ValueError(f"OD receipt source {source_id!r} needs a lowercase SHA-256 hash")
        seen.add(source_id)
        record = {
            "source_id": source_id,
            "role": source.get("role"),
            "kind": source.get("kind", source.get("type")),
            "format": source.get("format"),
            "size_bytes": source.get("size_bytes", source.get("bytes")),
            "sha256": digest,
            "description": source.get("description"),
            "metadata": {
                key: child
                for key, child in source.items()
                if key
                not in {
                    "source_id",
                    "logical_id",
                    "id",
                    "name",
                    "role",
                    "kind",
                    "type",
                    "format",
                    "size_bytes",
                    "bytes",
                    "sha256",
                    "source_sha256",
                    "immutable_sha256",
                    "content_sha256",
                    "hash",
                    "description",
                }
            },
        }
        if record["size_bytes"] is not None:
            if type(record["size_bytes"]) is not int or record["size_bytes"] < 0:
                raise ValueError(f"OD receipt source {source_id!r} has invalid size_bytes")
        records.append(record)
    return records


def _section_rows(value: Any, *, section: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        if isinstance(value.get("records"), Sequence) and not isinstance(value["records"], (str, bytes, bytearray)):
            return _section_rows(value["records"], section=section)
        # Adapters often group the same row type by fit/validation/holdout.
        # Restrict this interpretation to known partition names: a covariance
        # mapping has list-valued ``matrix`` and ``ordering`` fields too.
        partition_names = {
            "fit",
            "validation",
            "holdout",
            "forecast",
            "filtered",
            "smoothed",
            "excluded",
            "available",
            "missing",
        }
        partition_values = [value[name] for name in value if name in partition_names]
        grouped = bool(partition_values) and all(
            isinstance(child, Sequence)
            and not isinstance(child, (str, bytes, bytearray))
            and all(isinstance(item, Mapping) for item in child)
            for child in partition_values
        )
        if grouped:
            rows: list[dict[str, Any]] = []
            for partition, children in value.items():
                if partition not in partition_names:
                    continue
                for child in children:
                    row = dict(child)
                    row.setdefault("partition", str(partition))
                    rows.append(row)
            return rows
        if (
            section == "omissions"
            and value
            and all(not isinstance(child, (Mapping, Sequence)) for child in value.values())
        ):
            return [{"omission_id": str(identifier), "reason": reason} for identifier, reason in value.items()]
        return [dict(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if (
            section == "covariance"
            and value
            and all(isinstance(child, Sequence) and not isinstance(child, (str, bytes, bytearray)) for child in value)
        ):
            # A bare square matrix is one covariance record.  A list of
            # matrices remains a sequence of records.
            nested = any(
                child and isinstance(child[0], Sequence) and not isinstance(child[0], (str, bytes, bytearray))
                for child in value
            )
            if not nested:
                return [{"matrix": value}]
        rows: list[dict[str, Any]] = []
        for index, child in enumerate(value):
            if isinstance(child, Mapping):
                rows.append(dict(child))
            elif section == "covariance" and isinstance(child, Sequence):
                rows.append({"matrix": child})
            else:
                raise ValueError(f"OD {section} row {index} must be a JSON object")
        return rows
    raise ValueError(f"OD {section} must be an object or array of objects")


def _find_sections(results: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    sections: dict[str, list[dict[str, Any]]] = {}
    for section, aliases in _SECTION_ALIASES.items():
        value = None
        for alias in aliases:
            if alias in results:
                value = results[alias]
                break
        if section == "parameters" and isinstance(value, Mapping) and isinstance(value.get("names"), Sequence):
            names = list(value.get("names", []))
            values = value.get("values")
            sigmas = value.get("sigmas", value.get("standard_deviations"))
            units = value.get("units")
            rows = []
            for index, name in enumerate(names):
                if isinstance(values, Mapping):
                    parameter_value = values.get(name)
                elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
                    parameter_value = values[index] if index < len(values) else None
                else:
                    parameter_value = None
                row = {"parameter_name": name, "value": parameter_value}
                if isinstance(sigmas, Sequence) and not isinstance(sigmas, (str, bytes, bytearray)):
                    row["sigma"] = sigmas[index] if index < len(sigmas) else None
                if isinstance(units, Sequence) and not isinstance(units, (str, bytes, bytearray)):
                    row["units"] = units[index] if index < len(units) else None
                elif isinstance(units, str):
                    row["units"] = units
                rows.append(row)
            sections[section] = rows
        else:
            sections[section] = _section_rows(value, section=section)
    return sections


def _has_section(results: Mapping[str, Any], section: str) -> bool:
    return any(alias in results for alias in _SECTION_ALIASES[section])


def _normalize_adapter_results(results: Mapping[str, Any], method: str) -> dict[str, Any]:
    """Project common adapter envelopes onto the shared OD section names.

    Adapters retain their direct report under ``direct_report`` or a solver
    specific key.  This projection does not alter that report; it only adds
    stable rows for fields that all OD reviews need to query.
    """

    normalized = dict(results)
    if method in {"od_comparison", "od_monte_carlo", "od_sensitivity"}:
        decisions = []
        for case in results.get("cases", []):
            for estimator, child in case.get("estimators", {"base": case}).items():
                decisions.append(
                    {
                        "decision_id": f"{case['case_id']}/{estimator}",
                        "decision": "estimator_trial",
                        "status": child["disposition"],
                        "case_id": case["case_id"],
                        "seed": case["seed"],
                        "stream_id": case["stream_id"],
                        "estimator": estimator,
                        "sampled_parameters": case["sampled_parameters"],
                        "metrics": child.get("metrics"),
                        "reason": (child.get("error") or {}).get("message"),
                    }
                )
        normalized["decisions"] = decisions
        normalized["omissions"] = [
            dict(d, omission_id=d["decision_id"], kind="trial") for d in decisions if d["status"] != "completed"
        ]
    direct = normalized.get("direct_report")
    if not isinstance(direct, Mapping):
        direct = normalized.get("solver_result")
    if not isinstance(direct, Mapping):
        direct = normalized.get("evidence")
    if not isinstance(direct, Mapping):
        direct = normalized.get("report")
    if not isinstance(direct, Mapping):
        direct = normalized.get("solver_report")
    if not isinstance(direct, Mapping):
        direct = {}
    direct = dict(direct)

    # Bring direct-report spellings into the common top-level envelope.
    direct_aliases = {
        "observations": ("observations", "observation_records"),
        "residuals": ("residuals", "residual_records", "residual_ledger"),
        "covariance": (
            "covariance",
            "state_covariance_eci_km_s",
            "state_covariance",
            "covariance_native",
        ),
        "forecasts": ("forecasts", "forecast_predictions", "holdout_predictions", "validation_predictions"),
        "decisions": ("decisions", "decision_records"),
        "omissions": ("omissions", "omitted", "omitted_sessions"),
        "arcs": ("arcs", "arc_records"),
    }
    for section, aliases in direct_aliases.items():
        if _has_section(normalized, section):
            continue
        for alias in aliases:
            if alias in direct:
                normalized[section] = direct[alias]
                break

    if not _has_section(normalized, "parameters"):
        for candidate in ("estimated_parameters", "parameter_records", "parameterization"):
            if candidate in direct:
                normalized["parameters"] = direct[candidate]
                break

    # Sequential and tracking reports retain state/covariance records rather
    # than a separate solution object.  Preserve the last record as the
    # issued solution and expose the series as forecasts when useful.
    if not _has_section(normalized, "solutions"):
        candidate_state = None
        for key in (
            "fitted_state_eci_km_s",
            "estimated_state_eci_km_s",
            "state_eci_km_s",
            "state_eci_km_km_s",
            "estimated_initial_state_ric",
            "fitted_state",
            "estimated_state",
            "state",
            "estimated_elements",
            "fitted_elements",
            "mean_elements",
            "fitted_mean_elements",
            "fitted_tle",
            "product",
        ):
            if key in direct:
                candidate_state = direct[key]
                break
        records = direct.get("records")
        if candidate_state is None and isinstance(records, Sequence) and records:
            last = records[-1]
            if isinstance(last, Mapping):
                candidate_state = _pick(
                    last,
                    "filtered_state",
                    "smoothed_state",
                    "state",
                    "estimated_state",
                    "state_eci_km_s",
                    "state_eci_km_km_s",
                )
        if candidate_state is None:
            for phase in ("holdout", "fit", "validation"):
                phase_value = normalized.get(phase)
                phase_records = phase_value.get("records") if isinstance(phase_value, Mapping) else None
                if isinstance(phase_records, Sequence) and phase_records:
                    last = phase_records[-1]
                    if isinstance(last, Mapping):
                        candidate_state = _pick(
                            last,
                            "filtered_state",
                            "smoothed_state",
                            "state",
                            "estimated_state",
                            "state_eci_km_s",
                            "state_eci_km_km_s",
                        )
                    if candidate_state is not None:
                        break
        if candidate_state is not None or direct or normalized.get("method"):
            normalized["solutions"] = [
                {
                    "solution_id": f"{method}:issued",
                    "method": method,
                    "state": candidate_state,
                    "covariance": _pick(
                        direct,
                        "state_covariance_eci_km_s",
                        "covariance_native",
                        "parameter_covariance_native",
                        "covariance",
                    ),
                    "frame": _pick(direct, "frame", "inertial_frame", "state_frame"),
                    "epoch": _pick(direct, "epoch", "epoch_utc", "epoch_jd_utc"),
                    "status": _pick(direct, "status", "evidence_status") or normalized.get("status"),
                    "fit_count": _pick(direct, "fit_observation_count", "fit_sample_count"),
                    "holdout_count": _pick(direct, "holdout_observation_count", "holdout_sample_count"),
                }
            ]

    if not _has_section(normalized, "covariance"):
        for key in (
            "state_covariance_eci_km_s",
            "covariance_native",
            "covariance",
            "parameter_covariance_native",
        ):
            if key in direct:
                normalized["covariance"] = direct[key]
                break
    if not _has_section(normalized, "covariance"):
        # The covariance propagation and diagnostic adapters keep their
        # matrices in per-epoch ``records`` or correlated ``innovations``.
        # Project those records to one review row per scientific matrix while
        # retaining every original field in detail_json.
        candidate_records: list[Any] = []
        for key in ("records", "innovations"):
            value = direct.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                candidate_records.extend(value)
        covariance_rows = []
        covariance_context = {
            key: value
            for key, value in {
                "frame": _pick(direct, "frame", "reference_frame", "state_frame"),
                "units": _pick(direct, "units", "state_units"),
                "ordering": _pick(direct, "ordering", "state_order", "parameter_names"),
                "basis": _pick(direct, "basis", "coordinate_basis", "frame_basis"),
            }.items()
            if value is not None
        }
        for record in candidate_records:
            if not isinstance(record, Mapping):
                continue
            matrix = _pick(
                record,
                "covariance_eci_km_km_s",
                "joint_covariance",
                "covariance",
                "filtered_covariance",
                "state_covariance_eci_km_s",
                "parameter_covariance_native",
            )
            if matrix is not None:
                row = {**covariance_context, **dict(record), "matrix": matrix}
                covariance_rows.append(row)
        if covariance_rows:
            normalized["covariance"] = covariance_rows

    if not _has_section(normalized, "forecasts"):
        records = direct.get("records")
        if isinstance(records, Sequence):
            forecast_rows = [
                {
                    **dict(row),
                    "frame": row.get("frame", _pick(direct, "frame", "reference_frame", "state_frame")),
                    "units": row.get("units", _pick(direct, "units", "state_units")),
                }
                for row in records
                if isinstance(row, Mapping)
                and any(
                    key in row
                    for key in (
                        "forecast_state",
                        "predicted_state",
                        "state_eci_km_s",
                        "state_eci_km_km_s",
                        "holdout",
                        "innovation",
                    )
                )
            ]
            if forecast_rows:
                normalized["forecasts"] = forecast_rows
        if not _has_section(normalized, "forecasts"):
            holdout = normalized.get("holdout")
            if isinstance(holdout, Mapping) and isinstance(holdout.get("records"), Sequence):
                normalized["forecasts"] = holdout["records"]
        if not _has_section(normalized, "forecasts"):
            growth = direct.get("growth")
            if isinstance(growth, Sequence) and not isinstance(growth, (str, bytes, bytearray)):
                normalized["forecasts"] = [row for row in growth if isinstance(row, Mapping)]

    if not _has_section(normalized, "residuals"):
        # Covariance diagnostics report correlated innovation blocks.  Keep
        # each block queryable even when its innovation vector is intentionally
        # retained as a vector in detail_json rather than flattened or lost.
        innovations = direct.get("innovations")
        if isinstance(innovations, Sequence) and not isinstance(innovations, (str, bytes, bytearray)):
            normalized["residuals"] = [
                {
                    **dict(row),
                    "residual": row.get("joint_nis", row.get("gaussian_equivalent")),
                    "normalized_residual": row.get("nis_per_dof"),
                }
                for row in innovations
                if isinstance(row, Mapping)
            ]

    # Sequential receipts expose their fit/holdout records under phase
    # mappings instead of a top-level observation ledger.  Keep those rows in
    # the common tables while retaining the original phase envelopes.
    if not _has_section(normalized, "observations"):
        phase_rows: list[dict[str, Any]] = []
        for phase in ("fit", "validation", "holdout"):
            value = normalized.get(phase)
            if not isinstance(value, Mapping) or not isinstance(value.get("records"), Sequence):
                continue
            for row in value["records"]:
                if isinstance(row, Mapping):
                    phase_rows.append({"partition": phase, **dict(row)})
        if phase_rows:
            normalized["observations"] = phase_rows

    if not _has_section(normalized, "residuals"):
        phase_rows = []
        for phase in ("fit", "validation", "holdout"):
            value = normalized.get(phase)
            if not isinstance(value, Mapping) or not isinstance(value.get("records"), Sequence):
                continue
            for row in value["records"]:
                if isinstance(row, Mapping) and any(
                    key in row for key in ("residual", "innovation", "normalized_residual", "whitened_residual")
                ):
                    phase_rows.append({"partition": phase, **dict(row)})
        if phase_rows:
            normalized["residuals"] = phase_rows

    if not _has_section(normalized, "decisions"):
        solver = direct.get("solver")
        if isinstance(solver, Mapping) and isinstance(solver.get("decision_records"), Sequence):
            normalized["decisions"] = solver["decision_records"]

    # Normalize the lightweight observation records emitted by the batch
    # adapters.  Their IDs/times are intentionally kept in detail_json too.
    observations = normalized.get("observations")
    if observations is not None:
        observation_rows = _section_rows(observations, section="observations")
        normalized["observations"] = [
            {
                **row,
                "observation_id": row.get(
                    "observation_id",
                    row.get("measurement_id", row.get("sample_id", row.get("id", f"observation:{index:06d}"))),
                ),
                "time_s": row.get("time_s", row.get("time", row.get("elapsed_s", row.get("time_tai_seconds")))),
                "time_jd_utc": row.get("time_jd_utc", row.get("jd_utc")),
                "decision": row.get("decision", row.get("disposition")),
                "accepted": row.get(
                    "accepted",
                    True
                    if row.get("disposition") == "used_for_fit"
                    else False
                    if row.get("disposition") in {"scored_holdout", "excluded", "rejected", "withheld"}
                    else None,
                ),
            }
            for index, row in enumerate(observation_rows)
        ]

    return normalized


def _pick(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return _canonical_json(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        raise ValueError("OD receipt scientific numbers must be finite")
    return float(value)


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _boolean(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if type(value) is int and value in (0, 1):
        return int(value)
    return None


def _json_field(row: Mapping[str, Any], *names: str) -> str | None:
    value = _pick(row, *names)
    return None if value is None else _canonical_json(value)


def _common(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "object_id": _text(_pick(row, "object_id", "spacecraft", "target_id")),
        "solution_id": _text(_pick(row, "solution_id", "estimate_id")),
        "time_s": _number(_pick(row, "time_s", "elapsed_s")),
        "time_jd_utc": _number(_pick(row, "time_jd_utc", "jd_utc")),
        "epoch": _text(_pick(row, "epoch", "epoch_utc", "time_tag")),
        "partition": _text(_pick(row, "partition", "phase", "split")),
        "frame": _text(_pick(row, "frame", "reference_frame", "coordinate_frame")),
        "units": _text(_pick(row, "units", "unit")),
        "status": _text(_pick(row, "status", "evidence_status")),
    }


def _map_row(table: str, row: Mapping[str, Any], index: int) -> dict[str, Any]:
    common = _common(row)
    mapped: dict[str, Any] = {"row_index": index}
    if table == "od_arcs":
        mapped.update(
            {
                "arc_id": _text(_pick(row, "arc_id", "id", "record_id")),
                **{key: common[key] for key in ("object_id", "partition", "frame", "status") if key in common},
                "start_time_s": _number(_pick(row, "start_time_s", "start_s")),
                "end_time_s": _number(_pick(row, "end_time_s", "end_s")),
                "start_epoch": _text(_pick(row, "start_epoch", "start_time")),
                "end_epoch": _text(_pick(row, "end_epoch", "end_time")),
                "source_id": _text(_pick(row, "source_id", "source")),
                "observation_count": _integer(_pick(row, "observation_count", "observations", "count")),
            }
        )
    elif table == "od_observations":
        mapped.update(
            {
                **common,
                "observation_id": _text(_pick(row, "observation_id", "measurement_id", "id", "record_id")),
                "arc_id": _text(_pick(row, "arc_id")),
                "source_id": _text(_pick(row, "source_id", "source")),
                "station_id": _text(_pick(row, "station_id", "station")),
                "sensor_id": _text(_pick(row, "sensor_id", "sensor")),
                "measurement_type": _text(_pick(row, "measurement_type", "type", "kind")),
                "component": _text(_pick(row, "component", "component_name")),
                "observed": _number(_pick(row, "observed", "measurement", "observed_value")),
                "predicted": _number(_pick(row, "predicted", "predicted_value")),
                "value": _number(_pick(row, "value")),
                "sigma": _number(_pick(row, "sigma", "measurement_sigma", "standard_deviation")),
                "accepted": _boolean(_pick(row, "accepted")),
                "decision": _text(_pick(row, "decision", "disposition")),
            }
        )
    elif table == "od_solutions":
        mapped.update(
            {
                **common,
                "solution_id": _text(_pick(row, "solution_id", "id", "estimate_id")),
                "method": _text(_pick(row, "method", "solver_method")),
                "solution_type": _text(_pick(row, "solution_type", "type", "kind")),
                "state_json": _json_field(
                    row,
                    "state",
                    "estimate",
                    "estimated_state",
                    "state_eci_km_s",
                    "elements",
                    "mean_elements",
                    "fitted_elements",
                    "fitted_tle",
                    "product",
                ),
                "parameter_order_json": _json_field(row, "parameter_order", "parameters", "estimated_parameters"),
                "covariance_id": _text(_pick(row, "covariance_id")),
                "observation_count": _integer(_pick(row, "observation_count", "observations", "count")),
                "fit_count": _integer(_pick(row, "fit_count")),
                "validation_count": _integer(_pick(row, "validation_count")),
                "holdout_count": _integer(_pick(row, "holdout_count")),
                "residual_rms": _number(_pick(row, "residual_rms", "fit_residual_rms", "rms")),
                "normalized_rms": _number(_pick(row, "normalized_rms", "fit_whitened_rms", "whitened_rms")),
            }
        )
    elif table == "od_parameters":
        mapped.update(
            {
                "solution_id": _text(_pick(row, "solution_id", "estimate_id")),
                "object_id": common["object_id"],
                "parameter_name": _text(_pick(row, "parameter_name", "name", "parameter")),
                "value": _number(_pick(row, "value", "estimate")),
                "units": common["units"],
                "sigma": _number(_pick(row, "sigma", "standard_deviation")),
                "lower_bound": _number(_pick(row, "lower_bound", "lower")),
                "upper_bound": _number(_pick(row, "upper_bound", "upper")),
                "status": common["status"],
            }
        )
    elif table == "od_residuals":
        mapped.update(
            {
                **common,
                "residual_id": _text(_pick(row, "residual_id", "id", "record_id")),
                "observation_id": _text(_pick(row, "observation_id", "measurement_id")),
                "arc_id": _text(_pick(row, "arc_id")),
                "component": _text(_pick(row, "component", "component_name")),
                "observed": _number(_pick(row, "observed", "measurement", "observed_value")),
                "predicted": _number(_pick(row, "predicted", "predicted_value")),
                "residual": _number(_pick(row, "residual", "difference", "error")),
                "normalized_residual": _number(_pick(row, "normalized_residual", "whitened_residual", "normalized")),
                "innovation": _number(_pick(row, "innovation")),
                "innovation_sigma": _number(_pick(row, "innovation_sigma", "sigma")),
                "decision": _text(_pick(row, "decision", "disposition")),
            }
        )
    elif table == "od_covariance":
        matrix = _pick(
            row,
            "matrix",
            "covariance",
            "filtered",
            "predicted",
            "smoothed",
            "innovation_covariance",
            "parameter_covariance_native",
            "value",
        )
        dimension = _integer(_pick(row, "dimension", "dim"))
        if dimension is None and isinstance(matrix, Sequence) and not isinstance(matrix, (str, bytes, bytearray)):
            dimension = len(matrix)
        mapped.update(
            {
                **common,
                "covariance_id": _text(_pick(row, "covariance_id", "id", "record_id")),
                "basis": _text(_pick(row, "basis", "coordinate_basis", "frame_basis")),
                "dimension": dimension,
                "ordering_json": _json_field(row, "ordering", "state_order", "parameter_order"),
                "matrix_json": None if matrix is None else _canonical_json(matrix),
                "transformation_json": _json_field(row, "transformation", "transform", "mapping"),
                "condition_number": _number(_pick(row, "condition_number", "condition")),
                "positive_semidefinite": _boolean(_pick(row, "positive_semidefinite", "psd")),
            }
        )
    elif table == "od_forecasts":
        mapped.update(
            {
                **common,
                "forecast_id": _text(_pick(row, "forecast_id", "id", "record_id")),
                "horizon_s": _number(_pick(row, "horizon_s", "lead_s", "forecast_horizon_s")),
                "state_json": _json_field(row, "state", "forecast_state", "predicted_state", "state_eci_km_s"),
                "covariance_id": _text(_pick(row, "covariance_id")),
                "predicted_measurement": _number(_pick(row, "predicted_measurement", "predicted_value")),
                "predicted_units": _text(_pick(row, "predicted_units", "measurement_units")),
                "reference_id": _text(_pick(row, "reference_id", "truth_id", "reference")),
                "residual": _number(_pick(row, "residual", "forecast_error")),
                "normalized_residual": _number(_pick(row, "normalized_residual", "whitened_residual")),
            }
        )
    elif table == "od_decisions":
        mapped.update(
            {
                **common,
                "decision_id": _text(_pick(row, "decision_id", "id", "record_id")),
                "observation_id": _text(_pick(row, "observation_id", "measurement_id")),
                "decision": _text(_pick(row, "decision", "disposition", "action")),
                "accepted": _boolean(_pick(row, "accepted")),
                "reason": _text(_pick(row, "reason", "message")),
                "threshold": _number(_pick(row, "threshold", "gate_threshold")),
                "value": _number(_pick(row, "value", "nis", "score")),
            }
        )
    elif table == "od_omissions":
        mapped.update(
            {
                **common,
                "omission_id": _text(_pick(row, "omission_id", "id", "record_id")),
                "observation_id": _text(_pick(row, "observation_id", "measurement_id")),
                "source_id": _text(_pick(row, "source_id", "source")),
                "kind": _text(_pick(row, "kind", "omission_kind", "type")),
                "reason": _text(_pick(row, "reason", "message")),
            }
        )
    else:
        raise ValueError(f"Unknown OD review table {table!r}")
    mapped["detail_json"] = _canonical_json(dict(row))
    return mapped


def _normalize_rows(sections: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    stable_keys = {
        "od_arcs": ("arc_id", "arc"),
        "od_observations": ("observation_id", "observation"),
        "od_solutions": ("solution_id", "solution"),
        "od_parameters": ("parameter_name", "parameter"),
        "od_residuals": ("residual_id", "residual"),
        "od_covariance": ("covariance_id", "covariance"),
        "od_forecasts": ("forecast_id", "forecast"),
        "od_decisions": ("decision_id", "decision"),
        "od_omissions": ("omission_id", "omission"),
    }
    normalized: dict[str, list[dict[str, Any]]] = {}
    for section, table in _SECTION_TABLES.items():
        key, prefix = stable_keys[table]
        table_rows = []
        for index, row in enumerate(sections[section]):
            value = dict(row)
            if value.get(key) is None or value.get(key) == "":
                value[key] = f"{prefix}:{index:06d}"
            table_rows.append(_map_row(table, value, index))
        normalized[table] = table_rows
    return normalized


def _schema_columns() -> dict[str, list[dict[str, Any]]]:
    columns: dict[str, list[dict[str, Any]]] = {}
    for table in _TABLE_ORDER:
        columns[table] = [
            {
                "name": name,
                "type": declaration.split()[0],
                "primary_key": "PRIMARY KEY" in declaration,
                "notnull": "NOT NULL" in declaration,
            }
            for name, declaration in _TABLE_COLUMNS[table]
        ]
    return columns


def _schema_json(row_counts: Mapping[str, int]) -> dict[str, Any]:
    columns = _schema_columns()
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "od_review",
        "format": "sqlite",
        "database": "run.sqlite",
        "od_review_schema": OD_REVIEW_SCHEMA,
        "compatibility": {
            "policy": COMPATIBILITY_POLICY,
            "breaking_change_requires_schema_version_bump": True,
            "scientific_tables": list(_TABLE_ORDER),
        },
        "tables": ["workflow_metadata", "od_manifest", "od_result_metadata", *_TABLE_ORDER],
        "columns": {
            "workflow_metadata": [
                {"name": name, "type": sql_type.split()[0], "primary_key": False, "notnull": "NOT NULL" in sql_type}
                for name, sql_type in (
                    ("schema", "TEXT NOT NULL"),
                    ("workflow_type", "TEXT NOT NULL"),
                    ("method", "TEXT NOT NULL"),
                    ("status", "TEXT NOT NULL"),
                    ("manifest_sha256", "TEXT NOT NULL"),
                    ("results_sha256", "TEXT NOT NULL"),
                    ("scientific_sha256", "TEXT NOT NULL"),
                    ("source_count", "INTEGER NOT NULL"),
                    ("table_counts_json", "TEXT NOT NULL"),
                )
            ],
            "od_manifest": [
                {
                    "name": name,
                    "type": sql_type.split()[0],
                    "primary_key": name == "manifest_sha256",
                    "notnull": "NOT NULL" in sql_type,
                }
                for name, sql_type in (
                    ("manifest_sha256", "TEXT PRIMARY KEY"),
                    ("manifest_json", "TEXT NOT NULL"),
                    ("source_count", "INTEGER NOT NULL"),
                    ("source_ids_json", "TEXT NOT NULL"),
                    ("source_sha256_json", "TEXT NOT NULL"),
                    ("status", "TEXT NOT NULL"),
                )
            ],
            "od_result_metadata": [
                {
                    "name": name,
                    "type": sql_type.split()[0],
                    "primary_key": name == "key",
                    "notnull": "NOT NULL" in sql_type,
                }
                for name, sql_type in (("key", "TEXT PRIMARY KEY"), ("value_json", "TEXT NOT NULL"))
            ],
            **columns,
        },
        "row_counts": dict(row_counts),
        "column_units": {
            "od_observations.observed": "declared by row.units",
            "od_observations.predicted": "declared by row.units",
            "od_observations.sigma": "declared by row.units",
            "od_residuals.residual": "declared by row.units",
            "od_covariance.matrix_json": "declared by row.units",
            "od_forecasts.state_json": "declared by row.frame and row.units",
        },
    }


def _create_table(conn: sqlite3.Connection, table: str) -> None:
    columns = ", ".join(f'"{name}" {declaration}' for name, declaration in _TABLE_COLUMNS[table])
    conn.execute(f'CREATE TABLE "{table}" ({columns})')


def _insert_rows(conn: sqlite3.Connection, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
    names = [name for name, _ in _TABLE_COLUMNS[table]]
    placeholders = ", ".join("?" for _ in names)
    columns = ", ".join(f'"{name}"' for name in names)
    conn.executemany(
        f'INSERT INTO "{table}" ({columns}) VALUES ({placeholders})',
        [[row.get(name) for name in names] for row in rows],
    )


def _write_sqlite(
    path: Path,
    *,
    method: str,
    status: str,
    manifest: Mapping[str, Any],
    sources: Sequence[Mapping[str, Any]],
    result_metadata: Mapping[str, Any],
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    manifest_sha256: str,
    results_sha256: str,
    scientific_sha256: str,
) -> dict[str, int]:
    counts = {table: (len(sources) if table == "od_sources" else len(rows[table])) for table in _TABLE_ORDER}
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA user_version = 1")
        conn.execute(
            """
            CREATE TABLE workflow_metadata (
                schema TEXT NOT NULL,
                workflow_type TEXT NOT NULL,
                method TEXT NOT NULL,
                status TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                results_sha256 TEXT NOT NULL,
                scientific_sha256 TEXT NOT NULL,
                source_count INTEGER NOT NULL,
                table_counts_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE od_manifest (
                manifest_sha256 TEXT PRIMARY KEY,
                manifest_json TEXT NOT NULL,
                source_count INTEGER NOT NULL,
                source_ids_json TEXT NOT NULL,
                source_sha256_json TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE TABLE od_result_metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        for table in _TABLE_ORDER:
            _create_table(conn, table)
        conn.execute(
            "INSERT INTO workflow_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                OD_REVIEW_SCHEMA,
                "orbit_determination",
                method,
                status,
                manifest_sha256,
                results_sha256,
                scientific_sha256,
                len(sources),
                _canonical_json(counts),
            ),
        )
        conn.execute(
            "INSERT INTO od_manifest VALUES (?, ?, ?, ?, ?, ?)",
            (
                manifest_sha256,
                _canonical_json(manifest),
                len(sources),
                _canonical_json([source["source_id"] for source in sources]),
                _canonical_json([source["sha256"] for source in sources]),
                status,
            ),
        )
        metadata_rows = [(str(key), _canonical_json(value)) for key, value in sorted(result_metadata.items())]
        conn.executemany("INSERT INTO od_result_metadata VALUES (?, ?)", metadata_rows)
        for source_index, source in enumerate(sources):
            conn.execute(
                "INSERT INTO od_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source_index,
                    source["source_id"],
                    _text(source.get("role")),
                    _text(source.get("kind")),
                    _text(source.get("format")),
                    source.get("size_bytes"),
                    source["sha256"],
                    _text(source.get("description")),
                    _canonical_json(source.get("metadata", {})),
                ),
            )
        for table in _TABLE_ORDER[1:]:
            _insert_rows(conn, table, rows[table])
        conn.commit()
    return counts


def _publish_without_overwrite(stage: Path, review_dir: Path, names: Sequence[str]) -> None:
    final_paths = [review_dir / name for name in names]
    if any(path.exists() or path.is_symlink() for path in final_paths):
        raise FileExistsError("OD review output already contains a review product")
    linked: list[Path] = []
    try:
        for name, final in zip(names, final_paths, strict=True):
            os.link(stage / name, final)
            linked.append(final)
    except Exception:
        for final in linked:
            try:
                final.unlink()
            except FileNotFoundError:
                pass
        raise


def _safe_output_dir(output_dir: Path) -> Path:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")
    if output_dir.exists() and output_dir.is_symlink():
        raise ValueError("OD review output directory must not be a symbolic link")
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = output_dir.resolve()
    if any(parent.is_symlink() for parent in (resolved, *resolved.parents)):
        raise ValueError("OD review output directory contains a symbolic-link component")
    return resolved


def write_review(
    output_dir: Path,
    method: str,
    results: dict,
    manifest: dict,
    *,
    workflow: Mapping[str, Any] | None = None,
    engineer: bool = False,
) -> None:
    """Write one standalone OD review product without replacing prior evidence.

    ``results`` contains JSON-ready scientific sections.  The writer accepts
    the canonical names ``observations``, ``solutions``, ``residuals``,
    ``covariance``, ``forecasts``, ``decisions`` and ``omissions`` plus the
    adapter aliases defined above.  ``manifest`` must bind at least one logical
    source ID to a lowercase SHA-256 digest and may not contain filesystem
    paths.  Existing review products are never overwritten.
    """

    if not isinstance(method, str) or _METHOD_RE.fullmatch(method) is None:
        raise ValueError("OD review method must be a short printable logical identifier")
    if not isinstance(results, dict):
        raise TypeError("OD review results must be a JSON-ready dict")
    if not isinstance(manifest, dict):
        raise TypeError("OD review manifest must be a dict")
    _canonical_json(results)
    _validate_manifest_tree(manifest)
    if workflow is not None:
        _canonical_json(workflow)
    sources = _source_records(manifest)
    normalized_results = _normalize_adapter_results(results, method)
    sections = _find_sections(normalized_results)
    rows = _normalize_rows(sections)
    results_sha256 = _digest(results)
    manifest_sha256 = _digest(manifest)
    scientific_payload = {"method": method, "sections": rows}
    scientific_sha256 = _digest(scientific_payload)
    status = str(results.get("status", manifest.get("status", "complete")))
    if not status or not all(char.isprintable() for char in status):
        raise ValueError("OD review status must be printable")

    result_metadata = {
        "method": method,
        "status": status,
        "result_summary": {
            str(key): value
            for key, value in results.items()
            if key not in {alias for aliases in _SECTION_ALIASES.values() for alias in aliases}
        },
    }
    table_counts = {table: (len(sources) if table == "od_sources" else len(rows[table])) for table in _TABLE_ORDER}
    workflow_manifest = {
        "schema": WORKFLOW_MANIFEST_SCHEMA,
        "review_schema": OD_REVIEW_SCHEMA,
        "workflow_type": "orbit_determination",
        "method": method,
        "status": status,
        "manifest_sha256": manifest_sha256,
        "results_sha256": results_sha256,
        "scientific_sha256": scientific_sha256,
        "sources": [
            {key: value for key, value in source.items() if key != "metadata"}
            | {"metadata": source.get("metadata", {})}
            for source in sources
        ],
        "sections": {
            section: {
                "table": _SECTION_TABLES[section],
                "row_count": len(sections[section]),
                "present": _has_section(normalized_results, section),
            }
            for section in _SECTION_ALIASES
        },
        "tables": table_counts,
        "recommended_queries": list(_REVIEW_QUERIES),
    }
    if workflow is not None:
        workflow_manifest["analyst_workflow"] = json.loads(_canonical_json(workflow))
        result_metadata["analyst_workflow"] = json.loads(_canonical_json(workflow))
    schema = _schema_json(table_counts)
    saved_views = {"views": list(_REVIEW_QUERIES)}

    output = _safe_output_dir(output_dir)
    review_dir = output / "review"
    review_dir.mkdir(exist_ok=True)
    if review_dir.is_symlink():
        raise ValueError("OD review directory must not be a symbolic link")
    stage = Path(tempfile.mkdtemp(prefix=".od-review-", dir=review_dir))
    try:
        _write_sqlite(
            stage / "run.sqlite",
            method=method,
            status=status,
            manifest=manifest,
            sources=sources,
            result_metadata=result_metadata,
            rows=rows,
            manifest_sha256=manifest_sha256,
            results_sha256=results_sha256,
            scientific_sha256=scientific_sha256,
        )
        (stage / "schema.json").write_text(
            json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (stage / "workflow_manifest.json").write_text(
            json.dumps(workflow_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (stage / "saved_views.json").write_text(
            json.dumps(saved_views, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        names = ("run.sqlite", "schema.json", "workflow_manifest.json", "saved_views.json")
        if engineer:
            from sim.review.od_engineer import build_engineer_review, describe_engineer_review

            packet = build_engineer_review(results)
            (stage / "engineer-review.json").write_text(
                json.dumps(packet, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
            (stage / "engineer-review.md").write_text(describe_engineer_review(packet), encoding="utf-8")
            names += ("engineer-review.json", "engineer-review.md")
        _publish_without_overwrite(stage, review_dir, names)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


__all__ = [
    "COMPATIBILITY_POLICY",
    "OD_REVIEW_SCHEMA",
    "SCHEMA_VERSION",
    "WORKFLOW_MANIFEST_SCHEMA",
    "write_review",
]

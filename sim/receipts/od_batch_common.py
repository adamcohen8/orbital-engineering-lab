"""Shared helpers for the standalone batch OD receipt adapters.

The receipt adapters in this package deliberately contain no propagation or
measurement-model implementation.  They resolve a declared input packet,
call the existing public estimator, and expose the estimator's evidence in a
small common envelope for the OD review writer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .core import plain

SCHEMA = "oel.receipt.od_batch.v1"
KIND = "oel.od_batch_result"


def require_mapping(value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")
    return dict(value)


def require_sources(sources: Mapping[str, Path]) -> dict[str, Path]:
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("sources must be a non-empty mapping of logical IDs to paths")
    out: dict[str, Path] = {}
    for key, value in sources.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("source identifiers must be non-empty strings")
        if not isinstance(value, Path):
            raise TypeError(f"sources[{key!r}] must be a pathlib.Path")
        path = value.expanduser()
        if not path.is_absolute():
            raise ValueError(f"source {key!r} must be an already-resolved absolute path")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"source {key!r} does not exist as a file: {path}")
        out[key] = path
    return out


def source_name(
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    *,
    fields: Sequence[str],
    suffixes: Sequence[str] = (),
    required: bool = True,
) -> str | None:
    """Resolve one logical input name without accepting executable paths.

    ``od.py`` has already resolved data-source paths.  Settings therefore
    refer to logical IDs, not arbitrary paths.  A single unambiguous source is
    accepted as a convenience for Python callers while authored studies still
    retain the explicit name in their normalized settings.
    """

    candidate: Any = None
    for field in fields:
        if field in settings:
            candidate = settings[field]
            break
    if candidate is not None:
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError(f"{field} must name a declared data source")
        name = candidate.strip()
        if name not in sources:
            raise ValueError(f"{field} refers to undeclared data source {name!r}")
        return name

    if len(sources) == 1:
        return next(iter(sources))
    if suffixes:
        matches = [key for key, path in sources.items() if path.suffix.lower() in set(suffixes)]
        if len(matches) == 1:
            return matches[0]
    if required:
        joined = ", ".join(fields)
        raise ValueError(f"one of {joined} must name a declared data source")
    return None


def source_receipts(sources: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Return stable, content-bound source records for a result envelope."""

    records: dict[str, dict[str, Any]] = {}
    for name, path in sorted(sources.items()):
        payload = path.read_bytes()
        records[name] = {
            "logical_id": name,
            "path": str(path),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return records


def load_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"source is not valid UTF-8 JSON: {path}") from exc


def nested(settings: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = settings.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def value_from(settings: Mapping[str, Any], section: str, name: str, default: Any = None) -> Any:
    if name in settings:
        return settings[name]
    return nested(settings, section).get(name, default)


def merge_defaults(settings: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(settings)
    for key, value in defaults.items():
        if key not in out:
            out[key] = value
    return out


def _first(report: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in report:
            return report[key]
    return None


def observation_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    fit_count: int | None = None,
    fit_boundary: float | None = None,
    time_key: str = "time_s",
    id_keys: Sequence[str] = ("measurement_id", "observation_id", "id"),
) -> list[dict[str, Any]]:
    """Build stable IDs/dispositions without changing the solver's rows."""

    result: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        item = dict(row)
        sample_id = next((str(item[key]) for key in id_keys if item.get(key) is not None), f"observation:{index:06d}")
        if fit_count is not None:
            partition = "fit" if index < int(fit_count) else "holdout"
        elif fit_boundary is not None:
            value = float(item[time_key])
            partition = "fit" if value <= float(fit_boundary) else "holdout"
        else:
            declared = str(item.get("partition", "unassigned") or "unassigned").lower()
            partition = declared if declared in {"fit", "holdout", "excluded"} else "unassigned"
        result.append(
            {
                "sample_id": sample_id,
                "source_index": index,
                "partition": partition,
                "time": item.get(time_key),
                "disposition": "used_for_fit"
                if partition == "fit"
                else ("scored_holdout" if partition == "holdout" else "excluded"),
            }
        )
    return result


def _partition(report: Mapping[str, Any]) -> Any:
    return _first(report, "observation_partition", "partition")


def make_result(
    method: str,
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    report: Mapping[str, Any],
    *,
    observations: Sequence[Mapping[str, Any]] = (),
    observation_fit_count: int | None = None,
    observation_fit_boundary: float | None = None,
    observation_time_key: str = "time_s",
    adapter: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the common review payload while retaining the direct report."""

    direct = dict(report)
    parameter_names = _first(direct, "parameter_names", "selected_parameters")
    if parameter_names is None:
        parameter_names = list(
            dict(direct.get("parameterization", {}) or {}).get("estimated_parameter_names", []) or []
        )
    covariance = _first(direct, "covariance_native", "covariance", "state_covariance")
    residuals = _first(direct, "residual_records", "residuals", "residual", "residual_audit")
    fit_metrics = _first(direct, "fit_metrics", "fit_statistics")
    holdout_metrics = _first(direct, "holdout_metrics", "holdout_statistics")
    if fit_metrics is None and isinstance(direct.get("state_space_metrics"), Mapping):
        fit_metrics = direct["state_space_metrics"].get("final_fit")
    if holdout_metrics is None and isinstance(direct.get("state_space_metrics"), Mapping):
        holdout_metrics = direct["state_space_metrics"].get("final_holdout")
    if fit_metrics is None and isinstance(direct.get("estimator"), Mapping):
        fit_metrics = direct["estimator"].get("fit_metrics")
    if holdout_metrics is None and isinstance(direct.get("estimator"), Mapping):
        holdout_metrics = direct["estimator"].get("holdout_metrics")

    observations_payload = list(
        observation_records(
            observations,
            fit_count=observation_fit_count,
            fit_boundary=observation_fit_boundary,
            time_key=observation_time_key,
        )
    )
    fit_observation_rows = [row for row in observations_payload if row["partition"] == "fit"]
    holdout_observation_rows = [row for row in observations_payload if row["partition"] == "holdout"]
    direct_fit_count = _first(direct, "fit_observation_count", "fit_sample_count")
    direct_holdout_count = _first(direct, "holdout_observation_count", "holdout_sample_count")
    fit_count = int(direct_fit_count) if isinstance(direct_fit_count, (int, float)) else len(fit_observation_rows)
    holdout_count = (
        int(direct_holdout_count) if isinstance(direct_holdout_count, (int, float)) else len(holdout_observation_rows)
    )
    residual_records = residuals if isinstance(residuals, list) else []
    residual_partitions = {
        str(item.get("partition"))
        for item in residual_records
        if isinstance(item, Mapping) and item.get("partition") is not None
    }
    if residual_partitions & {"fit", "holdout"}:
        fit_residual_records = [
            item for item in residual_records if isinstance(item, Mapping) and item.get("partition") == "fit"
        ]
        holdout_residual_records = [
            item for item in residual_records if isinstance(item, Mapping) and item.get("partition") == "holdout"
        ]
    else:
        fit_residual_records = residual_records
        holdout_residual_records = residual_records if holdout_count else []
    partition_value = _partition(direct)
    partition_summary = dict(partition_value) if isinstance(partition_value, Mapping) else {}
    result: dict[str, Any] = {
        "schema_version": SCHEMA,
        "schema": SCHEMA,
        "kind": KIND,
        "method": method,
        "adapter": adapter or method,
        "settings": dict(settings),
        "sources": source_receipts(sources),
        "observation_partition": partition_value,
        "observations": observations_payload,
        "boundary": {
            "fit_count": fit_count,
            "holdout_count": holdout_count,
            "fit_sample_ids": [row["sample_id"] for row in fit_observation_rows],
            "holdout_sample_ids": [row["sample_id"] for row in holdout_observation_rows],
            "solver_partition": partition_value,
        },
        "parameters": {
            "names": list(parameter_names) if isinstance(parameter_names, (list, tuple)) else parameter_names,
            "values": _first(direct, "estimated_parameters", "values", "estimated_elements"),
            "units": _first(direct, "parameter_units", "units"),
            "ordering": list(parameter_names) if isinstance(parameter_names, (list, tuple)) else parameter_names,
        },
        "covariance": covariance,
        "covariance_contract": {
            "parameter_order": list(parameter_names) if isinstance(parameter_names, (list, tuple)) else parameter_names,
            "basis": direct.get("reference_frame", direct.get("frame", "")),
            "source": "direct_solver_report",
        },
        "residuals": residuals,
        "fit": {"count": fit_count, "records": fit_residual_records, "metrics": fit_metrics},
        "holdout": {
            "count": holdout_count,
            "metrics": holdout_metrics,
            "records": holdout_residual_records,
            "status": (
                "evaluated"
                if holdout_metrics is not None
                else str(partition_summary.get("holdout_status", "not_evaluated"))
            ),
        },
        "forecast": _first(direct, "forecast_uncertainty", "forecast", "covariance_forecast"),
        "solver": _first(direct, "solver", "refinement", "estimator"),
        "solver_report": direct,
        "direct_solver_parity": {
            "status": "direct_owner_used",
            "fit_sample_ids_preserved": True,
            "holdout_assimilated": False,
        },
        "quality_gates": direct.get("quality_gates"),
        "direct_report": direct,
        "evidence_status": (
            dict(direct.get("quality_gates", {}) or {}).get("evidence_status")
            if isinstance(direct.get("quality_gates"), Mapping)
            else ("ready" if fit_count > 0 and holdout_count > 0 else "review_required")
        ),
    }
    artifact_fields = {
        key: direct[key]
        for key in (
            "report_json_path",
            "report_md_path",
            "residual_csv_path",
            "fit_residuals_csv",
            "holdout_errors_csv",
            "residual_csv",
            "residual_plot_path",
            "review_database",
        )
        if key in direct
    }
    if artifact_fields:
        result["artifact"] = artifact_fields
    if extra:
        result.update(dict(extra))
    return plain(result)


def output_root(output_dir: Path) -> Path:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")
    requested = output_dir.expanduser()
    if not requested.is_absolute():
        raise ValueError("output_dir must be an absolute pathlib.Path")
    if requested.is_symlink():
        raise ValueError("output_dir must not be a symlink")
    root = requested.resolve()
    if root.exists() and not root.is_dir():
        raise ValueError(f"output_dir must be a directory: {root}")
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"output_dir must be absent or empty: {root}")
    return root

"""Bounded CCSDS TDM batch OD receipt adapter."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sim.analysis.tracking_od import TrackingOdProblem, assess_tdm_orbit_determination
from sim.interchange.ccsds_tdm import read_tdm_kvn

from .od_batch_common import (
    load_json,
    make_result,
    output_root,
    require_mapping,
    require_sources,
    source_name,
)

METHODS = ("tdm_batch",)
_TDM_FIELDS = ("tdm", "tdm_source", "tracking_data", "observations")
_PROBLEM_FIELDS = ("problem", "problem_source", "tracking_problem")


def resolve_settings(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    if method != METHODS[0]:
        raise ValueError(f"unsupported TDM batch method {method!r}")
    source_map = require_sources(sources)
    out = dict(require_mapping(settings, field="settings"))
    if "method" in out:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    out.setdefault("tdm", source_name(out, source_map, fields=_TDM_FIELDS, suffixes=(".tdm", ".kvn")))
    # A TDM problem is deliberately a separate declared input.  Do not copy
    # its estimator settings into a competing receipt section.
    if "problem" not in out:
        candidates = [key for key in source_map if key != out.get("tdm")]
        if len(candidates) == 1:
            out["problem"] = candidates[0]
        else:
            out["problem"] = source_name(out, source_map, fields=_PROBLEM_FIELDS, suffixes=(".json",), required=False)
    out.setdefault("adapter", "ccsds_tdm_reduced_geometric")
    return out


def _problem(path: Path) -> dict[str, Any]:
    raw = load_json(path)
    if not isinstance(raw, Mapping):
        raise ValueError("TDM OD problem source must be a JSON object")
    problem = dict(raw)
    # TrackingOdProblem is the authoritative validator for this route.
    TrackingOdProblem.from_mapping(problem)
    return problem


def validate(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    if method != METHODS[0]:
        raise ValueError(f"unsupported TDM batch method {method!r}")
    source_map = require_sources(sources)
    raw_settings = require_mapping(settings, field="settings")
    allowed = set(_TDM_FIELDS) | set(_PROBLEM_FIELDS) | {"adapter"}
    if unknown := set(raw_settings) - allowed:
        raise ValueError(f"unknown tdm settings: {sorted(unknown)}")

    if "method" in raw_settings:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    tdm_name = source_name(raw_settings, source_map, fields=_TDM_FIELDS, suffixes=(".tdm", ".kvn"))
    assert tdm_name is not None
    problem_name = source_name(raw_settings, source_map, fields=_PROBLEM_FIELDS, suffixes=(".json",), required=False)
    if problem_name is None:
        candidates = [key for key in source_map if key != tdm_name]
        if len(candidates) != 1:
            raise ValueError("tdm_batch requires one declared tracking-OD problem source")
        problem_name = candidates[0]
    message = read_tdm_kvn(source_map[tdm_name])
    problem = _problem(source_map[problem_name])
    # Confirm that this is the reduced geometric TDM route before any solver
    # artifacts are created.  The solver itself repeats these checks at run.
    if str(problem.get("measurement_semantics", "") or "") != "reduced_geometric":
        raise ValueError("tdm_batch requires measurement_semantics='reduced_geometric'")
    if len(message.segments) < 1:
        raise ValueError("TDM source contains no segments")


def _dataset_rows(output: Path, report: Mapping[str, Any]) -> list[dict[str, Any]]:
    path = output / "normalized_tracking_dataset.json"
    if not path.is_file():
        return []
    try:
        data = load_json(path)
    except ValueError:
        return []
    rows = [dict(row) for row in list(dict(data or {}).get("measurement_rows", []) or []) if isinstance(row, Mapping)]
    ledger = list(dict(report.get("authoritative_holdout_prediction", {}) or {}).get("prediction_ledger", []) or [])
    holdout_ids = {str(row.get("measurement_id")) for row in ledger if row.get("measurement_id") is not None}
    for row in rows:
        row["partition"] = "holdout" if str(row.get("measurement_id")) in holdout_ids else "fit"
    return rows


def _residual_rows(output: Path, report: Mapping[str, Any]) -> list[dict[str, Any]]:
    artifact = dict(report.get("artifacts", {}) or {}).get("residual_csv")
    relative = artifact.get("path") if isinstance(artifact, Mapping) else None
    path = output / str(relative) if relative else output / "estimator" / "ground_sensor_od_residuals.csv"
    if not path.is_file():
        return []
    numeric = {
        "time_jd_utc",
        "time_s",
        "observed",
        "predicted",
        "residual",
        "sigma",
        "normalized_residual",
        "whitened_residual",
    }
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            record = {
                key: (float(value) if key in numeric and value not in {"", None} else value)
                for key, value in row.items()
                if key
                in {
                    "measurement_id",
                    "station_id",
                    "partition",
                    "time_jd_utc",
                    "time_s",
                    "component",
                    "observed",
                    "predicted",
                    "residual",
                    "sigma",
                    "normalized_residual",
                    "whitened_residual",
                }
            }
            records.append(record)
    return records


def run(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    validate(method, settings, sources)
    source_map = require_sources(sources)
    tdm_name = source_name(settings, source_map, fields=_TDM_FIELDS, suffixes=(".tdm", ".kvn"))
    assert tdm_name is not None
    problem_name = source_name(settings, source_map, fields=_PROBLEM_FIELDS, suffixes=(".json",), required=False)
    if problem_name is None:
        candidates = [key for key in source_map if key != tdm_name]
        if len(candidates) != 1:
            raise ValueError("tdm_batch requires one declared tracking-OD problem source")
        problem_name = candidates[0]
    message = read_tdm_kvn(source_map[tdm_name])
    problem = _problem(source_map[problem_name])
    output = output_root(output_dir)
    report = assess_tdm_orbit_determination(message, problem, output_dir=output)
    estimator = dict(report.get("estimator", {}) or {})
    common_report = dict(report)
    residual_records = _residual_rows(output, report)
    common_report.update(
        {
            "method": estimator.get("method", "tdm_ground_station_batch"),
            "solver": estimator.get("solver"),
            "fit_metrics": estimator.get("fit_metrics"),
            "holdout_metrics": estimator.get("holdout_metrics"),
            "covariance": estimator.get("state_covariance_eci"),
            "parameter_names": estimator.get("state_covariance_order"),
            "estimated_parameters": estimator.get("fitted_state_eci_km_km_s"),
            "residual_records": residual_records
            or dict(report.get("authoritative_holdout_prediction", {}) or {}).get("prediction_ledger", []),
        }
    )
    rows = _dataset_rows(output, report)
    return make_result(
        method,
        settings,
        source_map,
        common_report,
        observations=rows,
        observation_time_key="time_tai_seconds",
        adapter="ccsds_tdm_reduced_geometric_batch",
        extra={"tdm_source": tdm_name, "problem_source": problem_name, "direct_evidence": report},
    )

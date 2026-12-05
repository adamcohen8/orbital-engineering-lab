"""Content-bound SQLite evidence for post-processed imaging analyses.

The simulation review store remains the source trajectory evidence. This module
owns derived imaging products and never mutates a source review store. A
product is published only after its database and manifest are complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from sim.review.workspace import (
    REVIEW_QUERY_DEFAULT_MAX_RESULT_BYTES,
    REVIEW_QUERY_DEFAULT_MAX_VALUE_BYTES,
    ReviewQueryError,
    _read_only_authorizer,
    _validate_select_sql,
    _value_size_bytes,
)
from sim.security.input_reads import (
    SecureReadChanged,
    SecureReadError,
    SecureReadRoot,
    secure_read_primitives_available,
    sqlite_connection_from_snapshot,
    sqlite_snapshot_bytes,
)

IMAGING_REVIEW_CONTRACT = "oel.imaging.review.v1"
IMAGING_SCHEMA_VERSION = 1
MANIFEST_NAME = "imaging_manifest.json"
DATABASE_NAME = "imaging_review.sqlite"

# Keep the imaging reader on the same bounded-input and bounded-response
# contract as the ordinary protected review reader.  The database limit is
# intentionally the existing MCP review-store ceiling: a dense global grid
# can be large, but it must still be finite before any SQLite bytes are
# copied into memory.
IMAGING_MAX_MANIFEST_BYTES = 5_000_000
IMAGING_MAX_DATABASE_BYTES = 1_000_000_000
IMAGING_MAX_ROWS = 1_000
IMAGING_MAX_VM_STEPS = 250_000
IMAGING_MAX_VALUE_BYTES = REVIEW_QUERY_DEFAULT_MAX_VALUE_BYTES
IMAGING_MAX_RESULT_BYTES = REVIEW_QUERY_DEFAULT_MAX_RESULT_BYTES


class ImagingStoreError(ValueError):
    """Raised when an imaging product is malformed or its identity is invalid."""


@dataclass(frozen=True)
class _ImagingSnapshot:
    """One descriptor-bound, content-checked imaging product snapshot."""

    product_dir: Path
    database_path: Path
    manifest_bytes: bytes
    database_bytes: bytes
    manifest_record: Mapping[str, int | str]
    database_record: Mapping[str, int | str]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _finite(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and value == value and abs(value) != float("inf"))


def _text(value: Any, *, name: str, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ImagingStoreError(f"{name} must be a non-empty string.")
    return value.strip()


def _number(value: Any, *, name: str, required: bool = False) -> float | None:
    if value is None and not required:
        return None
    if not _finite(value):
        raise ImagingStoreError(f"{name} must be a finite number.")
    return float(value)


def _optional_digest(value: Any, *, name: str) -> str | None:
    if value is None:
        return None
    text = _text(value, name=name)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ImagingStoreError(f"{name} must be a lowercase SHA-256 digest.")
    return text


def _record_json(record: Mapping[str, Any], *, known: set[str]) -> str:
    extra = {key: value for key, value in record.items() if key not in known}
    try:
        return _json(extra)
    except (TypeError, ValueError) as exc:
        raise ImagingStoreError("Imaging record contains a value that cannot be serialized.") from exc


def _normalise_analysis(analysis: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(analysis, Mapping):
        raise ImagingStoreError("analysis must be a mapping.")
    analysis_id = _text(analysis.get("analysis_id"), name="analysis_id")
    source_run_id = _text(analysis.get("source_run_id"), name="source_run_id")
    request = analysis.get("request", analysis.get("analysis_request", {}))
    if not isinstance(request, Mapping):
        raise ImagingStoreError("analysis request must be a mapping.")
    request = json.loads(_json(request))
    record = {
        "analysis_id": analysis_id,
        "source_run_id": source_run_id,
        "source_database_sha256": _optional_digest(analysis.get("source_database_sha256"), name="source_database_sha256"),
        "source_config_sha256": _optional_digest(analysis.get("source_config_sha256"), name="source_config_sha256"),
        "model_version": _text(analysis.get("model_version", "unspecified"), name="model_version"),
        "request_json": _json(request),
        "request_sha256": _digest(request),
        "scene_json": _json(analysis.get("scene", {})),
        "pointing_json": _json(analysis.get("pointing", {})),
        "time_start_s": _number(analysis.get("time_start_s"), name="time_start_s"),
        "time_end_s": _number(analysis.get("time_end_s"), name="time_end_s"),
        "status": _text(analysis.get("status", "complete"), name="status"),
        "completeness_disposition": _text(analysis.get("completeness_disposition", "complete"), name="completeness_disposition"),
        "extra_json": _record_json(analysis, known={
            "analysis_id", "source_run_id", "source_database_sha256", "source_config_sha256", "model_version",
            "request", "analysis_request", "scene", "pointing", "time_start_s", "time_end_s", "status",
            "completeness_disposition",
        }),
    }
    if (record["time_start_s"] is not None and record["time_end_s"] is not None
            and record["time_start_s"] > record["time_end_s"]):
        raise ImagingStoreError("analysis time_start_s must be at or before time_end_s.")
    return record


def _normalise_collection(collection: Mapping[str, Any], *, analysis_id: str) -> dict[str, Any]:
    if not isinstance(collection, Mapping):
        raise ImagingStoreError("collection must be a mapping.")
    record = {
        "collection_id": _text(collection.get("collection_id"), name="collection_id"),
        "analysis_id": analysis_id,
        "spacecraft_id": _text(collection.get("spacecraft_id", collection.get("object_id", "unknown")), name="spacecraft_id"),
        "payload_id": _text(collection.get("payload_id", "unknown"), name="payload_id"),
        "mode": _text(collection.get("mode", "unknown"), name="mode"),
        "view_kind": _text(collection.get("view_kind", "simulated_acquisitions"), name="view_kind"),
        "start_s": _number(collection.get("start_s"), name="start_s", required=True),
        "end_s": _number(collection.get("end_s"), name="end_s", required=True),
        "start_utc": _text(collection.get("start_utc"), name="start_utc", required=False),
        "end_utc": _text(collection.get("end_utc"), name="end_utc", required=False),
        "acquisition_json": _json(collection.get("acquisition", {})),
        "extra_json": _record_json(collection, known={
            "collection_id", "analysis_id", "spacecraft_id", "object_id", "payload_id", "mode", "view_kind",
            "start_s", "end_s", "start_utc", "end_utc", "acquisition",
        }),
    }
    if record["end_s"] < record["start_s"]:
        raise ImagingStoreError(f"collection {record['collection_id']!r} has end_s before start_s.")
    return record


_OBS_KNOWN = {
    "observation_id", "analysis_id", "point_product_id", "acquisition_id", "spacecraft_id", "payload_id", "mode",
    "view_kind", "point_lat_deg", "point_lon_deg", "point_height_km", "start_s", "end_s", "start_utc", "end_utc",
    "resolution_axis_1_m", "resolution_axis_2_m", "coarser_axis_m", "ground_range_m", "azimuth_m", "gsd_axis_1_m",
    "gsd_axis_2_m", "ground_azimuth_m", "slant_azimuth_m", "range_projection_m",
    "ground_resolution_convention", "ground_resolution_disposition", "ground_resolution_reason",
    "resolution_criterion", "snr_db", "cnr_db", "scr_db", "nesz_db", "disposition", "reason_code", "quality_json",
    "provenance_json", "quality", "provenance",
}


def _normalise_observation(observation: Mapping[str, Any], *, analysis_id: str) -> dict[str, Any]:
    if not isinstance(observation, Mapping):
        raise ImagingStoreError("point observation must be a mapping.")
    start = _number(observation.get("start_s"), name="observation.start_s", required=True)
    end = _number(observation.get("end_s"), name="observation.end_s", required=True)
    if end < start:
        raise ImagingStoreError("point observation end_s must be at or after start_s.")
    lat = _number(observation.get("point_lat_deg"), name="point_lat_deg", required=True)
    lon = _number(observation.get("point_lon_deg"), name="point_lon_deg", required=True)
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ImagingStoreError("point latitude/longitude is outside WGS84 bounds.")
    values: dict[str, Any] = {
        "observation_id": _text(observation.get("observation_id"), name="observation_id"),
        "analysis_id": analysis_id,
        "point_product_id": _text(observation.get("point_product_id", analysis_id), name="point_product_id"),
        "acquisition_id": _text(observation.get("acquisition_id"), name="acquisition_id"),
        "spacecraft_id": _text(observation.get("spacecraft_id", "unknown"), name="spacecraft_id"),
        "payload_id": _text(observation.get("payload_id", "unknown"), name="payload_id"),
        "mode": _text(observation.get("mode", "unknown"), name="mode"),
        "view_kind": _text(observation.get("view_kind", "simulated_acquisitions"), name="view_kind"),
        "point_lat_deg": lat,
        "point_lon_deg": lon,
        "point_height_km": _number(observation.get("point_height_km", 0.0), name="point_height_km", required=True),
        "start_s": start,
        "end_s": end,
        "start_utc": _text(observation.get("start_utc"), name="start_utc", required=False),
        "end_utc": _text(observation.get("end_utc"), name="end_utc", required=False),
    }
    values["resolution_criterion"] = _text(
        observation.get("resolution_criterion"),
        name="resolution_criterion",
        required=False,
    )
    for name in (
        "resolution_axis_1_m", "resolution_axis_2_m", "coarser_axis_m", "ground_range_m", "azimuth_m",
        "ground_azimuth_m", "slant_azimuth_m", "range_projection_m",
        "gsd_axis_1_m", "gsd_axis_2_m", "snr_db", "cnr_db", "scr_db", "nesz_db",
    ):
        values[name] = _number(observation.get(name), name=name)
    values["ground_resolution_convention"] = _text(
        observation.get("ground_resolution_convention"),
        name="ground_resolution_convention",
        required=False,
    )
    values["ground_resolution_disposition"] = _text(
        observation.get("ground_resolution_disposition"),
        name="ground_resolution_disposition",
        required=False,
    )
    values["ground_resolution_reason"] = _text(
        observation.get("ground_resolution_reason"),
        name="ground_resolution_reason",
        required=False,
    )
    if (values["coarser_axis_m"] is None and values["resolution_axis_1_m"] is not None
            and values["resolution_axis_2_m"] is not None):
        values["coarser_axis_m"] = max(values["resolution_axis_1_m"], values["resolution_axis_2_m"])
    values.update({
        "disposition": _text(observation.get("disposition", "qualifying"), name="disposition"),
        "reason_code": _text(observation.get("reason_code"), name="reason_code", required=False),
        "quality_json": _json(observation.get("quality", {})),
        "provenance_json": _json(observation.get("provenance", {})),
        "extra_json": _record_json(observation, known=_OBS_KNOWN),
    })
    return values


def _normalise_cell(cell: Mapping[str, Any], *, analysis_id: str) -> dict[str, Any]:
    if not isinstance(cell, Mapping):
        raise ImagingStoreError("cell observation must be a mapping.")
    cell_index = cell.get("cell_index")
    if not isinstance(cell_index, int) or isinstance(cell_index, bool) or cell_index < 0:
        raise ImagingStoreError("cell_index must be a non-negative integer.")
    start = _number(cell.get("start_s"), name="cell.start_s", required=True)
    end = _number(cell.get("end_s"), name="cell.end_s", required=True)
    if end < start:
        raise ImagingStoreError("cell end_s must be at or after start_s.")
    latitude = _number(cell.get("point_lat_deg"), name="cell.point_lat_deg")
    longitude = _number(cell.get("point_lon_deg"), name="cell.point_lon_deg")
    if latitude is not None and not -90.0 <= latitude <= 90.0:
        raise ImagingStoreError("cell point latitude is outside WGS84 bounds.")
    if longitude is not None and not -180.0 <= longitude <= 180.0:
        raise ImagingStoreError("cell point longitude is outside WGS84 bounds.")
    return {
        "cell_index": cell_index,
        "analysis_id": analysis_id,
        "collection_id": _text(cell.get("collection_id"), name="collection_id", required=False),
        "view_kind": _text(cell.get("view_kind", "simulated_acquisitions"), name="view_kind"),
        "start_s": start,
        "end_s": end,
        "point_lat_deg": latitude,
        "point_lon_deg": longitude,
        "metric_json": _json(cell.get("metrics", {})),
        "disposition": _text(cell.get("disposition", "qualifying"), name="disposition"),
        "extra_json": _record_json(cell, known={"cell_index", "analysis_id", "collection_id", "view_kind", "start_s", "end_s", "point_lat_deg", "point_lon_deg", "metrics", "disposition"}),
    }


def _normalise_evaluated_points(value: Any) -> list[dict[str, Any]]:
    """Normalize materialized-point membership into a queryable side table."""

    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ImagingStoreError("metadata.evaluated_points must be a sequence of point mappings.")
    rows: list[dict[str, Any]] = []
    point_ids: set[str] = set()
    coordinates: set[tuple[float, float, float]] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ImagingStoreError(f"metadata.evaluated_points[{index}] must be a mapping.")
        latitude = _number(item.get("latitude_deg"), name=f"evaluated_points[{index}].latitude_deg", required=True)
        longitude = _number(item.get("longitude_deg"), name=f"evaluated_points[{index}].longitude_deg", required=True)
        height = _number(
            item.get("point_height_km", item.get("altitude_km", 0.0)),
            name=f"evaluated_points[{index}].point_height_km",
            required=True,
        )
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise ImagingStoreError(f"metadata.evaluated_points[{index}] is outside WGS84 bounds.")
        point_product_id = _text(item.get("point_product_id"), name="point_product_id", required=False) or f"point-{index:08d}"
        if point_product_id in point_ids:
            raise ImagingStoreError(f"metadata.evaluated_points contains duplicate point_product_id {point_product_id!r}.")
        coordinate = (latitude, longitude, height)
        if coordinate in coordinates:
            raise ImagingStoreError(
                "metadata.evaluated_points contains duplicate latitude/longitude/height coordinates."
            )
        point_ids.add(point_product_id)
        coordinates.add(coordinate)
        rows.append({
            "point_product_id": point_product_id,
            "point_lat_deg": latitude,
            "point_lon_deg": longitude,
            "point_height_km": height,
            "extra_json": _record_json(
                item,
                known={"latitude_deg", "longitude_deg", "point_height_km", "altitude_km", "point_product_id"},
            ),
        })
    return rows


def _normalise_ground_track(value: Any) -> list[dict[str, Any]]:
    """Normalize a list or columnar ground track into bounded DB rows."""

    if value is None:
        return []
    if isinstance(value, Mapping):
        times = value.get("time_s", ())
        latitudes = value.get("latitude_deg", ())
        longitudes = value.get("longitude_deg", ())
        if not all(isinstance(item, (list, tuple)) for item in (times, latitudes, longitudes)):
            raise ImagingStoreError("metadata.ground_track columns must be sequences.")
        if not (len(times) == len(latitudes) == len(longitudes)):
            raise ImagingStoreError("metadata.ground_track columns must have equal lengths.")
        value = [
            {"time_s": time, "latitude_deg": latitude, "longitude_deg": longitude}
            for time, latitude, longitude in zip(times, latitudes, longitudes)
        ]
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ImagingStoreError("metadata.ground_track must be a sequence or column mapping.")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ImagingStoreError(f"metadata.ground_track[{index}] must be a mapping.")
        time_s = _number(item.get("time_s"), name=f"ground_track[{index}].time_s", required=True)
        latitude = _number(item.get("latitude_deg"), name=f"ground_track[{index}].latitude_deg", required=True)
        longitude = _number(item.get("longitude_deg"), name=f"ground_track[{index}].longitude_deg", required=True)
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise ImagingStoreError(f"metadata.ground_track[{index}] is outside WGS84 bounds.")
        rows.append({
            "sample_index": index,
            "time_s": time_s,
            "point_lat_deg": latitude,
            "point_lon_deg": longitude,
            "extra_json": _record_json(item, known={"time_s", "latitude_deg", "longitude_deg"}),
        })
    return rows


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE imaging_analyses (
            analysis_id TEXT PRIMARY KEY,
            contract TEXT NOT NULL,
            schema_version INTEGER NOT NULL,
            source_run_id TEXT NOT NULL,
            source_database_sha256 TEXT,
            source_config_sha256 TEXT,
            model_version TEXT NOT NULL,
            request_json TEXT NOT NULL,
            request_sha256 TEXT NOT NULL,
            scene_json TEXT NOT NULL,
            pointing_json TEXT NOT NULL,
            time_start_s REAL,
            time_end_s REAL,
            status TEXT NOT NULL,
            completeness_disposition TEXT NOT NULL,
            extra_json TEXT NOT NULL
        );
        CREATE TABLE imaging_collections (
            collection_id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL REFERENCES imaging_analyses(analysis_id),
            spacecraft_id TEXT NOT NULL,
            payload_id TEXT NOT NULL,
            mode TEXT NOT NULL,
            view_kind TEXT NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            start_utc TEXT,
            end_utc TEXT,
            acquisition_json TEXT NOT NULL,
            extra_json TEXT NOT NULL
        );
        CREATE TABLE imaging_point_observations (
            observation_id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL REFERENCES imaging_analyses(analysis_id),
            point_product_id TEXT NOT NULL,
            acquisition_id TEXT NOT NULL,
            spacecraft_id TEXT NOT NULL,
            payload_id TEXT NOT NULL,
            mode TEXT NOT NULL,
            view_kind TEXT NOT NULL,
            point_lat_deg REAL NOT NULL,
            point_lon_deg REAL NOT NULL,
            point_height_km REAL NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            start_utc TEXT,
            end_utc TEXT,
            resolution_axis_1_m REAL,
            resolution_axis_2_m REAL,
            coarser_axis_m REAL,
            ground_range_m REAL,
            azimuth_m REAL,
            ground_azimuth_m REAL,
            slant_azimuth_m REAL,
            range_projection_m REAL,
            gsd_axis_1_m REAL,
            gsd_axis_2_m REAL,
            snr_db REAL,
            cnr_db REAL,
            scr_db REAL,
            nesz_db REAL,
            disposition TEXT NOT NULL,
            reason_code TEXT,
            quality_json TEXT NOT NULL,
            provenance_json TEXT NOT NULL,
            resolution_criterion TEXT,
            ground_resolution_convention TEXT,
            ground_resolution_disposition TEXT,
            ground_resolution_reason TEXT,
            extra_json TEXT NOT NULL
        );
        CREATE TABLE imaging_cell_observations (
            analysis_id TEXT NOT NULL REFERENCES imaging_analyses(analysis_id),
            cell_index INTEGER NOT NULL,
            collection_id TEXT,
            view_kind TEXT NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            point_lat_deg REAL,
            point_lon_deg REAL,
            metric_json TEXT NOT NULL,
            disposition TEXT NOT NULL,
            extra_json TEXT NOT NULL,
            PRIMARY KEY (analysis_id, cell_index, collection_id, start_s)
        );
        CREATE TABLE imaging_product_metadata (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        CREATE TABLE imaging_evaluated_points (
            analysis_id TEXT NOT NULL REFERENCES imaging_analyses(analysis_id),
            point_product_id TEXT NOT NULL,
            point_lat_deg REAL NOT NULL,
            point_lon_deg REAL NOT NULL,
            point_height_km REAL NOT NULL,
            extra_json TEXT NOT NULL,
            PRIMARY KEY (analysis_id, point_product_id, point_lat_deg, point_lon_deg, point_height_km)
        );
        CREATE TABLE imaging_ground_track (
            analysis_id TEXT NOT NULL REFERENCES imaging_analyses(analysis_id),
            sample_index INTEGER NOT NULL,
            time_s REAL NOT NULL,
            point_lat_deg REAL NOT NULL,
            point_lon_deg REAL NOT NULL,
            extra_json TEXT NOT NULL,
            PRIMARY KEY (analysis_id, sample_index)
        );
        CREATE INDEX imaging_point_lookup ON imaging_point_observations(
            analysis_id, point_product_id, view_kind, point_lat_deg, point_lon_deg, start_s, end_s
        );
        CREATE INDEX imaging_point_analysis_time ON imaging_point_observations(
            analysis_id, view_kind, start_s, end_s, point_lat_deg, point_lon_deg
        );
        CREATE INDEX imaging_point_metric ON imaging_point_observations(
            analysis_id, point_product_id, disposition, coarser_axis_m, end_s, observation_id
        );
        CREATE INDEX imaging_cell_lookup ON imaging_cell_observations(analysis_id, view_kind, start_s, end_s);
        CREATE INDEX imaging_evaluated_lookup ON imaging_evaluated_points(
            analysis_id, point_lat_deg, point_lon_deg, point_height_km, point_product_id
        );
        CREATE INDEX imaging_ground_track_lookup ON imaging_ground_track(analysis_id, sample_index, time_s);
        """
    )


def _insert_records(
    connection: sqlite3.Connection,
    analysis: Mapping[str, Any],
    collections: list[Mapping[str, Any]],
    observations: list[Mapping[str, Any]],
    cells: list[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    evaluated_points: list[Mapping[str, Any]],
    ground_track: list[Mapping[str, Any]],
) -> None:
    analysis_columns = (
        "analysis_id", "contract", "schema_version", "source_run_id", "source_database_sha256",
        "source_config_sha256", "model_version", "request_json", "request_sha256", "scene_json",
        "pointing_json", "time_start_s", "time_end_s", "status", "completeness_disposition", "extra_json",
    )
    connection.execute(
        f"INSERT INTO imaging_analyses ({','.join(analysis_columns)}) VALUES ({','.join('?' for _ in analysis_columns)})",
        tuple(analysis[key] for key in analysis_columns),
    )
    collection_columns = (
        "collection_id", "analysis_id", "spacecraft_id", "payload_id", "mode", "view_kind", "start_s", "end_s",
        "start_utc", "end_utc", "acquisition_json", "extra_json",
    )
    for record in collections:
        connection.execute(
            f"INSERT INTO imaging_collections ({','.join(collection_columns)}) VALUES ({','.join('?' for _ in collection_columns)})",
            tuple(record[key] for key in collection_columns),
        )
    observation_columns = (
        "observation_id", "analysis_id", "point_product_id", "acquisition_id", "spacecraft_id", "payload_id", "mode",
        "view_kind", "point_lat_deg", "point_lon_deg", "point_height_km", "start_s", "end_s", "start_utc", "end_utc",
        "resolution_axis_1_m", "resolution_axis_2_m", "coarser_axis_m", "ground_range_m", "azimuth_m",
        "ground_azimuth_m", "slant_azimuth_m", "range_projection_m", "gsd_axis_1_m", "gsd_axis_2_m",
        "resolution_criterion", "snr_db", "cnr_db", "scr_db", "nesz_db", "disposition", "reason_code", "quality_json",
        "provenance_json", "ground_resolution_convention", "ground_resolution_disposition", "ground_resolution_reason",
        "extra_json",
    )
    for record in observations:
        connection.execute(
            f"INSERT INTO imaging_point_observations ({','.join(observation_columns)}) VALUES ({','.join('?' for _ in observation_columns)})",
            tuple(record[key] for key in observation_columns),
        )
    cell_columns = (
        "analysis_id", "cell_index", "collection_id", "view_kind", "start_s", "end_s", "point_lat_deg",
        "point_lon_deg", "metric_json", "disposition", "extra_json",
    )
    for record in cells:
        connection.execute(
            f"INSERT INTO imaging_cell_observations ({','.join(cell_columns)}) VALUES ({','.join('?' for _ in cell_columns)})",
            tuple(record[key] for key in cell_columns),
        )
    for record in evaluated_points:
        connection.execute(
            "INSERT INTO imaging_evaluated_points "
            "(analysis_id, point_product_id, point_lat_deg, point_lon_deg, point_height_km, extra_json) "
            "VALUES (?,?,?,?,?,?)",
            (
                analysis["analysis_id"], record["point_product_id"], record["point_lat_deg"],
                record["point_lon_deg"], record["point_height_km"], record["extra_json"],
            ),
        )
    for record in ground_track:
        connection.execute(
            "INSERT INTO imaging_ground_track "
            "(analysis_id, sample_index, time_s, point_lat_deg, point_lon_deg, extra_json) "
            "VALUES (?,?,?,?,?,?)",
            (
                analysis["analysis_id"], record["sample_index"], record["time_s"],
                record["point_lat_deg"], record["point_lon_deg"], record["extra_json"],
            ),
        )
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise ImagingStoreError("metadata keys must be non-empty strings.")
        connection.execute("INSERT INTO imaging_product_metadata VALUES (?,?)", (key, _json(value)))


def _manifest_for(
    analysis: Mapping[str, Any], *, database_sha256: str, product_content_sha256: str,
    counts: Mapping[str, int], metadata: Mapping[str, Any]
) -> dict[str, Any]:
    unsigned = {
        "schema": IMAGING_REVIEW_CONTRACT,
        "schema_version": IMAGING_SCHEMA_VERSION,
        "analysis_id": analysis["analysis_id"],
        "source_run_id": analysis["source_run_id"],
        "source_database_sha256": analysis.get("source_database_sha256"),
        "source_config_sha256": analysis.get("source_config_sha256"),
        "request_sha256": analysis["request_sha256"],
        "model_version": analysis["model_version"],
        "database_sha256": database_sha256,
        "product_content_sha256": product_content_sha256,
        "counts": dict(counts),
        "metadata": dict(metadata),
    }
    manifest = {**unsigned, "manifest_sha256": _digest(unsigned)}
    if len(_json(manifest).encode("utf-8")) > IMAGING_MAX_MANIFEST_BYTES:
        raise ImagingStoreError(
            f"Imaging manifest exceeds the {IMAGING_MAX_MANIFEST_BYTES}-byte publication budget; "
            "bulk evaluated points and ground track must remain in the SQLite product tables."
        )
    return manifest


def write_imaging_product(
    output_dir: str | Path,
    *,
    analysis: Mapping[str, Any],
    collections: Iterable[Mapping[str, Any]] = (),
    point_observations: Iterable[Mapping[str, Any]] = (),
    cell_observations: Iterable[Mapping[str, Any]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one immutable imaging product and return its verified manifest."""
    root = Path(output_dir).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise ImagingStoreError(f"Imaging output is not a directory: {root}")
    analysis_record = _normalise_analysis(analysis)
    analysis_record.update(contract=IMAGING_REVIEW_CONTRACT, schema_version=IMAGING_SCHEMA_VERSION)
    normalized_collections = [_normalise_collection(item, analysis_id=analysis_record["analysis_id"]) for item in collections]
    normalized_observations = [_normalise_observation(item, analysis_id=analysis_record["analysis_id"]) for item in point_observations]
    normalized_cells = [_normalise_cell(item, analysis_id=analysis_record["analysis_id"]) for item in cell_observations]
    if len({row["collection_id"] for row in normalized_collections}) != len(normalized_collections):
        raise ImagingStoreError("collection_id values must be unique.")
    if len({row["observation_id"] for row in normalized_observations}) != len(normalized_observations):
        raise ImagingStoreError("observation_id values must be unique.")
    metadata = dict(metadata or {})
    evaluated_points = _normalise_evaluated_points(metadata.pop("evaluated_points", None))
    ground_track = _normalise_ground_track(metadata.pop("ground_track", None))
    content_payload = {
        "analysis": analysis_record,
        "collections": normalized_collections,
        "point_observations": normalized_observations,
        "cell_observations": normalized_cells,
        "metadata": metadata,
        "evaluated_points": evaluated_points,
        "ground_track": ground_track,
    }
    product_content_sha256 = _digest(content_payload)
    expected_identity = {
        "analysis_id": analysis_record["analysis_id"],
        "source_run_id": analysis_record["source_run_id"],
        "request_sha256": analysis_record["request_sha256"],
        "source_database_sha256": analysis_record.get("source_database_sha256"),
        "source_config_sha256": analysis_record.get("source_config_sha256"),
        "model_version": analysis_record["model_version"],
        "product_content_sha256": product_content_sha256,
    }
    if root.exists():
        # Reuse is a content-identity operation, not merely a manifest-file
        # parse.  Validate the immutable analysis row and recorded counts so a
        # caller cannot make a tampered source digest look reusable by editing
        # only the manifest (even if it recomputes manifest_sha256).
        manifest = validate_imaging_product(root)
        if all(manifest.get(key) == value for key, value in expected_identity.items()):
            return manifest
        raise ImagingStoreError("Refusing to overwrite an existing imaging product with a different identity.")
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=str(root.parent)))
    try:
        database = temporary / DATABASE_NAME
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            _create_schema(connection)
            _insert_records(
                connection, analysis_record, normalized_collections, normalized_observations,
                normalized_cells, metadata, evaluated_points, ground_track,
            )
            connection.commit()
            connection.execute("VACUUM")
        database_bytes = database.stat().st_size
        if int(database_bytes) > IMAGING_MAX_DATABASE_BYTES:
            raise ImagingStoreError(
                f"Imaging review database exceeds the {IMAGING_MAX_DATABASE_BYTES}-byte publication budget."
            )
        database_sha256 = hashlib.sha256(database.read_bytes()).hexdigest()
        manifest = _manifest_for(
            analysis_record,
            database_sha256=database_sha256,
            product_content_sha256=product_content_sha256,
            counts={
                "analyses": 1,
                "collections": len(normalized_collections),
                "point_observations": len(normalized_observations),
                "cell_observations": len(normalized_cells),
                "evaluated_points": len(evaluated_points),
                "ground_track": len(ground_track),
            },
            metadata=metadata,
        )
        (temporary / MANIFEST_NAME).write_text(_json(manifest) + "\n", encoding="utf-8")
        os.replace(temporary, root)
    except OSError as exc:
        # A concurrent writer may publish the destination while this writer is
        # preparing its temporary directory. Reuse only an exact content
        # identity. Never return a receipt for a different product.
        if root.exists() and root.is_dir():
            try:
                existing = validate_imaging_product(root)
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
            if all(existing.get(key) == value for key, value in {
                **expected_identity,
                "product_content_sha256": product_content_sha256,
            }.items()):
                return existing
            raise ImagingStoreError("Concurrent imaging products have different identities at the destination.") from exc
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def _lexical_path(path: str | Path) -> Path:
    """Normalize a path without resolving symlinks."""

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return Path(os.path.abspath(candidate))


def _product_directory(path: str | Path) -> Path:
    candidate = _lexical_path(path)
    if candidate.name == DATABASE_NAME:
        return candidate.parent
    # Keep the product directory lexical.  The protected reader below opens
    # every component with O_NOFOLLOW, so this check must not call resolve().
    if candidate.suffix == ".sqlite":
        raise ImagingStoreError("Imaging review database must be named imaging_review.sqlite.")
    return candidate


def _database_path(path: str | Path) -> Path:
    product_dir = _product_directory(path)
    return product_dir / DATABASE_NAME


def _optional_file_record(
    reader: SecureReadRoot,
    name: str,
    *,
    maximum: int,
) -> dict[str, int | str] | None:
    try:
        return dict(reader.file_record(name, max_bytes=maximum))
    except FileNotFoundError:
        return None
    except NotADirectoryError as exc:
        raise ImagingStoreError("Imaging product input is missing or symbolic, or not a stable regular file.") from exc
    except SecureReadError as exc:
        if "read budget" in str(exc).lower():
            raise ImagingStoreError("Imaging product input exceeds its bounded read budget.") from exc
        raise ImagingStoreError("Imaging product input is missing or symbolic, or not a stable regular file.") from exc


def _capture_product_records(reader: SecureReadRoot) -> dict[str, dict[str, int | str] | None]:
    records = {
        MANIFEST_NAME: _optional_file_record(reader, MANIFEST_NAME, maximum=IMAGING_MAX_MANIFEST_BYTES),
        DATABASE_NAME: _optional_file_record(reader, DATABASE_NAME, maximum=IMAGING_MAX_DATABASE_BYTES),
        # A published imaging product is a standalone immutable database.  A
        # live rollback journal or WAL would mean that the manifest's digest
        # does not bind the logical SQLite state, so retain their records and
        # reject them below rather than silently opening a mixed source.
        f"{DATABASE_NAME}-wal": _optional_file_record(
            reader, f"{DATABASE_NAME}-wal", maximum=IMAGING_MAX_DATABASE_BYTES,
        ),
        f"{DATABASE_NAME}-shm": _optional_file_record(
            reader, f"{DATABASE_NAME}-shm", maximum=IMAGING_MAX_DATABASE_BYTES,
        ),
        f"{DATABASE_NAME}-journal": _optional_file_record(
            reader, f"{DATABASE_NAME}-journal", maximum=IMAGING_MAX_DATABASE_BYTES,
        ),
    }
    return records


def _read_protected_product(path: str | Path) -> _ImagingSnapshot:
    """Capture one product through a retained directory descriptor.

    The visible path is never handed to SQLite.  Both files are bounded,
    opened without following symlinks, and checked before/after the read.  A
    replacement of the product directory therefore cannot pair one manifest
    with another database, and an in-place source mutation is detected by the
    retained file records.
    """

    product_dir = _product_directory(path)
    try:
        reader = SecureReadRoot.open(product_dir, approved_roots=(product_dir.parent,))
    except (OSError, SecureReadError) as exc:
        raise ImagingStoreError("Imaging product directory is missing or symbolic.") from exc
    try:
        before = _capture_product_records(reader)
        manifest_record = before[MANIFEST_NAME]
        database_record = before[DATABASE_NAME]
        if manifest_record is None:
            raise ImagingStoreError("Imaging manifest is missing or symbolic.")
        if database_record is None:
            raise ImagingStoreError("Imaging review database is missing or symbolic.")
        sidecars = tuple(
            name for name in (f"{DATABASE_NAME}-wal", f"{DATABASE_NAME}-shm", f"{DATABASE_NAME}-journal")
            if before[name] is not None
        )
        if sidecars:
            raise ImagingStoreError(
                "Imaging review database has live SQLite sidecars: " + ", ".join(sidecars) + "."
            )
        try:
            manifest_bytes = reader.read_bytes(MANIFEST_NAME, max_bytes=IMAGING_MAX_MANIFEST_BYTES)
            database_bytes = sqlite_snapshot_bytes(
                reader,
                DATABASE_NAME,
                max_bytes=IMAGING_MAX_DATABASE_BYTES,
            )
        except (FileNotFoundError, NotADirectoryError, SecureReadError) as exc:
            raise ImagingStoreError("Imaging product could not be read as one stable snapshot.") from exc
        after = _capture_product_records(reader)
        if after != before:
            raise ImagingStoreError("Imaging product changed while its protected snapshot was captured.")
        if hashlib.sha256(manifest_bytes).hexdigest() != str(manifest_record["sha256"]):
            raise ImagingStoreError("Imaging manifest changed while it was being read.")
        if hashlib.sha256(database_bytes).hexdigest() != str(database_record["sha256"]):
            raise ImagingStoreError("Imaging review database changed while it was being read.")
        return _ImagingSnapshot(
            product_dir=product_dir,
            database_path=product_dir / DATABASE_NAME,
            manifest_bytes=manifest_bytes,
            database_bytes=database_bytes,
            manifest_record=manifest_record,
            database_record=database_record,
        )
    finally:
        reader.close()


def _read_legacy_product_file(path: Path, *, maximum: int) -> tuple[bytes, dict[str, int | str]]:
    """Bounded no-follow compatibility read for trusted local callers."""

    try:
        if path.is_symlink():
            raise SecureReadError(f"Imaging product source must not be symbolic: {path}")
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise SecureReadError(f"Imaging product source must be a regular file: {path}")
        if int(before.st_size) > int(maximum):
            raise SecureReadError(f"Imaging product source exceeds the {int(maximum)}-byte read budget.")
        with path.open("rb") as stream:
            payload = stream.read(int(maximum) + 1)
        after = path.stat()
        if (
            int(after.st_dev), int(after.st_ino), int(after.st_size), int(after.st_mtime_ns), int(after.st_ctime_ns), int(after.st_nlink)
        ) != (
            int(before.st_dev), int(before.st_ino), int(before.st_size), int(before.st_mtime_ns), int(before.st_ctime_ns), int(before.st_nlink)
        ) or len(payload) != int(after.st_size):
            raise SecureReadChanged("Imaging product source changed during its read.")
        if len(payload) > int(maximum):
            raise SecureReadError(f"Imaging product source exceeds the {int(maximum)}-byte read budget.")
        return payload, {
            "bytes": int(len(payload)),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "st_dev": int(after.st_dev),
            "st_ino": int(after.st_ino),
            "mtime_ns": int(after.st_mtime_ns),
            "ctime_ns": int(after.st_ctime_ns),
            "nlink": int(after.st_nlink),
        }
    except (OSError, SecureReadError) as exc:
        raise ImagingStoreError("Imaging product source could not be read securely.") from exc


def _parse_manifest(manifest_bytes: bytes, *, database_bytes: bytes) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise ImagingStoreError("Imaging manifest is not valid JSON.") from exc
    if (not isinstance(manifest, dict) or manifest.get("schema") != IMAGING_REVIEW_CONTRACT
            or manifest.get("schema_version") != IMAGING_SCHEMA_VERSION):
        raise ImagingStoreError("Unsupported imaging manifest contract.")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    try:
        expected_manifest_digest = _digest(unsigned)
    except (TypeError, ValueError) as exc:
        raise ImagingStoreError("Imaging manifest contains a non-canonical JSON value.") from exc
    if manifest.get("manifest_sha256") != expected_manifest_digest:
        raise ImagingStoreError("Imaging manifest digest mismatch.")
    actual_db = hashlib.sha256(database_bytes).hexdigest()
    if manifest.get("database_sha256") != actual_db:
        raise ImagingStoreError("Imaging review database digest mismatch.")
    return manifest


def _verify_manifest_analysis_row(manifest: Mapping[str, Any], database_bytes: bytes) -> None:
    """Bind manifest source identity to the immutable database row.

    The manifest is intentionally not a trust boundary by itself: a caller
    with write access could recompute ``manifest_sha256`` after changing a
    source digest.  Verify the identity fields against the checked SQLite
    snapshot before exposing the manifest through the lightweight read API.
    """

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite_connection_from_snapshot(database_bytes)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        rows = connection.execute(
            "SELECT analysis_id, source_run_id, source_database_sha256, source_config_sha256, "
            "request_sha256, model_version FROM imaging_analyses LIMIT 2"
        ).fetchall()
    except (sqlite3.Error, MemoryError) as exc:
        raise ImagingStoreError("Imaging review database could not be inspected securely.") from exc
    finally:
        if connection is not None:
            connection.close()
    if len(rows) != 1:
        raise ImagingStoreError("Imaging product must contain exactly one analysis row.")
    row = rows[0]
    for key in (
        "analysis_id", "source_run_id", "source_database_sha256", "source_config_sha256",
        "request_sha256", "model_version",
    ):
        if row[key] != manifest.get(key):
            raise ImagingStoreError(f"Imaging manifest and analysis identity disagree for {key}.")


def _product_snapshot(path: str | Path, *, protected: bool) -> _ImagingSnapshot:
    if protected:
        if not secure_read_primitives_available():
            raise ImagingStoreError("Protected imaging review access is unavailable on this host.")
        return _read_protected_product(path)
    product_dir = _product_directory(path)
    database = product_dir / DATABASE_NAME
    manifest_path = product_dir / MANIFEST_NAME
    manifest_bytes, manifest_record = _read_legacy_product_file(
        manifest_path, maximum=IMAGING_MAX_MANIFEST_BYTES,
    )
    database_bytes, database_record = _read_legacy_product_file(
        database, maximum=IMAGING_MAX_DATABASE_BYTES,
    )
    for sidecar in (
        database.with_name(f"{DATABASE_NAME}-wal"),
        database.with_name(f"{DATABASE_NAME}-shm"),
        database.with_name(f"{DATABASE_NAME}-journal"),
    ):
        if sidecar.exists() or sidecar.is_symlink():
            raise ImagingStoreError("Imaging review database has live SQLite sidecars.")
    return _ImagingSnapshot(
        product_dir=product_dir,
        database_path=database,
        manifest_bytes=manifest_bytes,
        database_bytes=database_bytes,
        manifest_record=manifest_record,
        database_record=database_record,
    )


def read_imaging_manifest(path: str | Path, *, protected: bool | None = None) -> dict[str, Any]:
    """Read and verify a bounded imaging manifest and its SQLite digest.

    The default selects the descriptor-bound protected route when available;
    callers that explicitly need the legacy pathname route must opt into
    ``protected=False``.
    """

    if protected is not None and not isinstance(protected, bool):
        raise TypeError("protected must be a bool or None.")
    use_protected = secure_read_primitives_available() if protected is None else protected
    snapshot = _product_snapshot(path, protected=bool(use_protected))
    manifest = _parse_manifest(snapshot.manifest_bytes, database_bytes=snapshot.database_bytes)
    _verify_manifest_analysis_row(manifest, snapshot.database_bytes)
    return manifest


class ImagingReviewStore:
    """Read-only access to one verified imaging product.

    Protected access captures the manifest and SQLite database through an
    anchored descriptor and then deserializes the checked bytes into a private
    in-memory connection.  The visible product path is never reopened by
    SQLite.  ``protected=False`` is retained only for trusted local callers
    that explicitly require the historical pathname compatibility route; it
    still uses a bounded snapshot and a read-only authorizer.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        protected: bool | None = None,
        max_rows: int = IMAGING_MAX_ROWS,
        max_vm_steps: int = IMAGING_MAX_VM_STEPS,
        max_value_bytes: int | None = IMAGING_MAX_VALUE_BYTES,
        max_result_bytes: int | None = IMAGING_MAX_RESULT_BYTES,
    ):
        if protected is not None and not isinstance(protected, bool):
            raise TypeError("protected must be a bool or None.")
        self.protected = secure_read_primitives_available() if protected is None else protected
        self.database = _database_path(path)
        self.manifest = read_imaging_manifest(self.database, protected=self.protected)
        self._manifest_identity = self.manifest.get("manifest_sha256")
        self._connection: sqlite3.Connection | None = None
        self._database_snapshot: bytes | None = None
        self._point_observation_columns: frozenset[str] = frozenset()
        self._table_names: frozenset[str] = frozenset()
        self.max_rows = max(1, int(max_rows))
        self.max_vm_steps = max(1, int(max_vm_steps))
        self.max_value_bytes = None if max_value_bytes is None else max(1, int(max_value_bytes))
        self.max_result_bytes = None if max_result_bytes is None else max(1, int(max_result_bytes))

    def __enter__(self) -> ImagingReviewStore:
        try:
            snapshot = _product_snapshot(self.database, protected=self.protected)
            manifest = _parse_manifest(snapshot.manifest_bytes, database_bytes=snapshot.database_bytes)
            if manifest.get("manifest_sha256") != self._manifest_identity:
                raise ImagingStoreError("Imaging product identity changed between protected reads.")
            connection = sqlite_connection_from_snapshot(snapshot.database_bytes)
            connection.row_factory = sqlite3.Row
            # Set query_only before installing the authorizer: SQLite emits a
            # PRAGMA action while changing this connection setting, whereas
            # all subsequent public operations are SELECT/WITH only.
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_read_only_authorizer)
            self._connection = connection
            self._database_snapshot = snapshot.database_bytes
            self.manifest = manifest
            self._verify_manifest_analysis_identity()
            self._table_names = frozenset(
                row["name"] for row in self._query("SELECT name FROM sqlite_master WHERE type = 'table'")
            )
            self._point_observation_columns = frozenset(
                self._columns("imaging_point_observations")
            )
            return self
        except ImagingStoreError:
            self.__exit__(None, None, None)
            raise
        except (OSError, SecureReadError, sqlite3.Error, MemoryError) as exc:
            self.__exit__(None, None, None)
            raise ImagingStoreError("Imaging review database could not be opened securely.") from exc

    def __exit__(self, *_: Any) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self._database_snapshot = None
        self._point_observation_columns = frozenset()
        self._table_names = frozenset()

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise ImagingStoreError("ImagingReviewStore must be used as a context manager.")
        return self._connection

    def _verify_manifest_analysis_identity(self) -> None:
        """Bind public manifest identity to the immutable analysis row."""

        rows = self._query(
            "SELECT analysis_id, source_run_id, source_database_sha256, source_config_sha256, "
            "request_sha256, model_version FROM imaging_analyses LIMIT 2",
        )
        if len(rows) != 1:
            raise ImagingStoreError("Imaging product must contain exactly one analysis row.")
        row = rows[0]
        for key in (
            "analysis_id", "source_run_id", "source_database_sha256", "source_config_sha256",
            "request_sha256", "model_version",
        ):
            if row.get(key) != self.manifest.get(key):
                raise ImagingStoreError(f"Imaging manifest and analysis identity disagree for {key}.")

    def _columns(self, table: str) -> tuple[str, ...]:
        # The table names are internal constants, not user-provided SQL.  A
        # zero-row SELECT keeps this compatibility probe inside the same
        # SELECT-only authorizer used by public callers and works with v1
        # products that predate the typed criterion column.
        if table not in {
            "imaging_analyses", "imaging_collections", "imaging_point_observations",
            "imaging_cell_observations", "imaging_product_metadata", "imaging_evaluated_points",
            "imaging_ground_track",
        }:
            raise ImagingStoreError("Unknown imaging review table.")
        cursor = self.connection.execute(f'SELECT * FROM "{table}" LIMIT 0')
        return tuple(str(item[0]) for item in (cursor.description or ()))

    @property
    def has_resolution_criterion(self) -> bool:
        """Whether the product has the typed resolution criterion column."""

        if self._connection is None:
            raise ImagingStoreError("ImagingReviewStore must be used as a context manager.")
        return "resolution_criterion" in self._point_observation_columns

    def has_point_observation_column(self, column: str) -> bool:
        """Return whether a point-observation column exists in this product.

        Imaging products are intentionally read without migration.  This
        small typed probe lets review queries select newly added provenance
        columns while continuing to read v1 products created before those
        columns existed.
        """

        if self._connection is None:
            raise ImagingStoreError("ImagingReviewStore must be used as a context manager.")
        return str(column) in self._point_observation_columns

    def has_table(self, table: str) -> bool:
        """Return whether a compatibility product exposes one typed table."""

        if self._connection is None:
            raise ImagingStoreError("ImagingReviewStore must be used as a context manager.")
        return str(table) in self._table_names

    @property
    def resolution_criterion_state(self) -> str:
        """Expose whether criterion provenance is typed or legacy-untyped."""

        return "typed" if self.has_resolution_criterion else "legacy_untyped"

    def _query(self, statement: str, parameters: Mapping[str, Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        try:
            validated = _validate_select_sql(statement)
        except ReviewQueryError as exc:
            raise ImagingStoreError(str(exc)) from exc
        try:
            previous_limit = (
                self.connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
                if hasattr(self.connection, "getlimit") else None
            )
            if self.max_value_bytes is not None and hasattr(self.connection, "setlimit"):
                self.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, self.max_value_bytes)
            steps = 0

            def abort_long_query() -> int:
                nonlocal steps
                steps += 1000
                return 1 if steps > self.max_vm_steps else 0

            self.connection.set_progress_handler(abort_long_query, 1000)
            try:
                # Install the value and VM budgets before preparing/stepping
                # the statement.  A SELECT can perform work during execute()
                # (for example, a scalar expression or CTE), so installing
                # the handler only around fetchone() leaves an unbounded
                # pre-fetch window.
                cursor = self.connection.execute(validated, parameters)
                columns = [str(item[0]) for item in (cursor.description or [])]
                if len(set(columns)) != len(columns):
                    raise ImagingStoreError("Imaging review query column names must be unique.")
                rows: list[dict[str, Any]] = []
                result_bytes = 0
                for index in range(self.max_rows + 1):
                    row = cursor.fetchone()
                    if row is None:
                        break
                    if index >= self.max_rows:
                        raise ImagingStoreError("Imaging review query exceeded the row budget.")
                    converted: dict[str, Any] = {}
                    for column_index, column in enumerate(columns):
                        value = row[column_index]
                        value_bytes = _value_size_bytes(value)
                        if self.max_value_bytes is not None and value_bytes > self.max_value_bytes:
                            raise ImagingStoreError("Imaging review query value exceeds the per-value byte budget.")
                        result_bytes += len(column.encode("utf-8")) + value_bytes
                        if self.max_result_bytes is not None and result_bytes > self.max_result_bytes:
                            raise ImagingStoreError("Imaging review query result exceeds the response-size budget.")
                        converted[column] = value
                    rows.append(converted)
            finally:
                self.connection.set_progress_handler(None, 0)
                if previous_limit is not None:
                    self.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, previous_limit)
            return rows
        except ImagingStoreError:
            raise
        except sqlite3.Error as exc:
            raise ImagingStoreError(f"Imaging review query failed: {exc}") from exc

    def query(
        self,
        statement: str,
        parameters: Mapping[str, Any] | tuple[Any, ...] = (),
        *,
        max_rows: int | None = None,
        max_vm_steps: int | None = None,
        max_value_bytes: int | None = None,
        max_result_bytes: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one bounded SELECT/WITH query against the immutable snapshot."""

        old = (self.max_rows, self.max_vm_steps, self.max_value_bytes, self.max_result_bytes)
        try:
            if max_rows is not None:
                self.max_rows = max(1, int(max_rows))
            if max_vm_steps is not None:
                self.max_vm_steps = max(1, int(max_vm_steps))
            if max_value_bytes is not None:
                self.max_value_bytes = max(1, int(max_value_bytes))
            if max_result_bytes is not None:
                self.max_result_bytes = max(1, int(max_result_bytes))
            return self._query(statement, parameters)
        finally:
            self.max_rows, self.max_vm_steps, self.max_value_bytes, self.max_result_bytes = old

    def _foreign_key_check(self) -> list[tuple[Any, ...]]:
        """Run the internal integrity PRAGMA on a private snapshot connection."""

        if self._database_snapshot is None:
            raise ImagingStoreError("ImagingReviewStore must be used as a context manager.")
        try:
            with closing(sqlite_connection_from_snapshot(self._database_snapshot)) as connection:
                return connection.execute("PRAGMA foreign_key_check").fetchall()
        except (sqlite3.Error, MemoryError) as exc:
            raise ImagingStoreError("Could not validate imaging database foreign keys.") from exc


def validate_imaging_product(path: str | Path) -> dict[str, Any]:
    """Validate manifest, schema, foreign keys, and recorded row counts."""
    with ImagingReviewStore(path) as store:
        # Use the manifest captured by this same immutable store snapshot.
        # Reading it once before opening the store creates a TOCTOU window in
        # which a concurrent replacement could pair one valid manifest with
        # another valid database having the same row counts.
        manifest = dict(store.manifest)
        names = {row["name"] for row in store.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
        required = {
            "imaging_analyses", "imaging_collections", "imaging_point_observations",
            "imaging_cell_observations", "imaging_product_metadata",
        }
        manifest_counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
        if "evaluated_points" in manifest_counts or "ground_track" in manifest_counts:
            required.update({"imaging_evaluated_points", "imaging_ground_track"})
        if not required <= names:
            raise ImagingStoreError("Imaging review database is missing required tables.")
        counts = {
            "analyses": store.query("SELECT COUNT(*) AS n FROM imaging_analyses")[0]["n"],
            "collections": store.query("SELECT COUNT(*) AS n FROM imaging_collections")[0]["n"],
            "point_observations": store.query("SELECT COUNT(*) AS n FROM imaging_point_observations")[0]["n"],
            "cell_observations": store.query("SELECT COUNT(*) AS n FROM imaging_cell_observations")[0]["n"],
        }
        if "imaging_evaluated_points" in names:
            counts["evaluated_points"] = store.query("SELECT COUNT(*) AS n FROM imaging_evaluated_points")[0]["n"]
        if "imaging_ground_track" in names:
            counts["ground_track"] = store.query("SELECT COUNT(*) AS n FROM imaging_ground_track")[0]["n"]
        foreign = store._foreign_key_check()
    if foreign:
        raise ImagingStoreError("Imaging review database has a foreign-key violation.")
    if counts != manifest.get("counts"):
        raise ImagingStoreError("Imaging manifest counts differ from the database.")
    return manifest

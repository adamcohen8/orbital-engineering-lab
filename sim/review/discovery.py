"""Bounded discovery of completed-run review products.

The single-run review database remains the source trajectory evidence.  Derived
products, such as imaging products, keep their own immutable database and
manifest.  This module only discovers those products and verifies the identity
links that let a caller choose the matching read-only review surface.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any, Mapping, Protocol

from sim.review.analysis_products import discover_analysis_product
from sim.review.queries import workflow_view_queries
from sim.review.workspace import ReviewStoreNotFoundError, ReviewWorkspace
from sim.security.input_reads import (
    SecureReadError,
    SecureReadRoot,
    secure_read_primitives_available,
)

DISCOVERY_SCHEMA = "oel.review.product_discovery.v1"
MAX_SUMMARY_BYTES = 10_000_000
MAX_MANIFEST_BYTES = 5_000_000
MAX_PRODUCTS = 100
MAX_DATABASE_BYTES = 1_000_000_000
MAX_DISCOVERY_ENTRIES = 128
# A product scan reads at most eight bounded manifests (plus bounded summary
# and workflow files), keeping inspect/MCP work finite for large directories.
MAX_DISCOVERY_MANIFESTS = 8
_ANALYSIS_PRODUCT_KINDS = (
    "mission_scheduling", "constellation_design", "orbit_lifetime",
    "orbit_lifetime_comparison", "spacecraft_power",
)

_PRODUCT_MANIFESTS = {
    "imaging_manifest.json": ("imaging", "imaging_review.sqlite"),
    "quality_manifest.json": ("imaging_quality", "quality_review.sqlite"),
}

_OD_TABLE_KINDS = {
    "iod_hypotheses": "initial_orbit_determination",
    "ogp_od_run": "ogp_mean_element_od",
    "sequential_od_run": "sequential_od",
    "integrated_relative_od_run": "integrated_relative_od",
    "relative_od_models": "integrated_relative_od",
    "slr_normal_points": "slr_od",
    "tracking_od_run": "tracking_od",
    "ground_od_run": "ground_sensor_od",
    "ground_od_systematic_parameters": "ground_sensor_od",
}

_OD_MANIFEST_KINDS: dict[str, dict[str, Any]] = {
    # These are producer-owned manifest contracts.  A filename alone is not
    # evidence of a product: each entry below requires the producer's schema
    # or workflow tag and the identifying fields that make the receipt useful.
    "pro_slr_od_manifest.json": {
        "product_kind": "slr_od_evidence",
        "equals": {"schema_version": "oel.pro_slr_od_manifest.v1"},
        "text_fields": ("status",),
        "digest_fields": ("problem_sha256", "result_sha256"),
        "list_fields": ("files",),
    },
    "od_dataset_manifest.json": {
        "product_kind": "od_dataset",
        "equals": {"schema_version": 1, "kind": "oel.od_dataset_manifest"},
        "text_fields": ("dataset_id",),
        "digest_fields": ("manifest_fingerprint_sha256",),
        "list_fields": ("sources",),
    },
    "od_solution.json": {
        "product_kind": "od_solution",
        "equals": {"schema_version": 1, "kind": "oel.od_solution"},
        "text_fields": ("solution_id", "capability_id", "quality_state", "claim_level"),
        "digest_fields": ("fingerprint_sha256",),
    },
    "ground_measurement_od_manifest.json": {
        "product_kind": "ground_measurement_od",
        "equals": {"workflow": "scale_ground_station_measurement_od"},
        "text_fields": ("status", "object_id"),
        "nonnegative_int_fields": ("measurement_count",),
    },
    "ground_sensor_od_manifest.json": {
        "product_kind": "ground_sensor_od",
        "equals": {"workflow": "scale_ground_sensor_od"},
        "text_fields": ("status", "object_id"),
        "nonnegative_int_fields": ("measurement_count",),
    },
    "sgp4_ground_sensor_od_manifest.json": {
        "product_kind": "sgp4_ground_sensor_od",
        "equals": {"workflow": "scale_sgp4_ground_sensor_od"},
        "text_fields": ("status", "object_id"),
        "nonnegative_int_fields": ("measurement_count",),
    },
    "ogp_ground_sensor_od_manifest.json": {
        "product_kind": "ogp_ground_sensor_od",
        "equals": {"workflow": "scale_ogp_ground_sensor_od"},
        "text_fields": ("status", "object_id"),
        "nonnegative_int_fields": ("measurement_count",),
    },
}


class _BoundedReader(Protocol):
    """The small descriptor-bound surface needed by product discovery."""

    def read_bytes(self, relative: str | Path, *, max_bytes: int | None = None) -> bytes: ...

    def file_record(self, relative: str | Path, *, max_bytes: int | None = None) -> dict[str, int | str]: ...

    def entry_stat(self, relative: str | Path) -> Any: ...

    def list_names(self, relative: str | Path = ".", *, max_entries: int | None = None) -> tuple[str, ...]: ...


def _relative(root: Path, path: Path) -> str:
    if path == root:
        return "."
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Review product path is outside the output directory.") from exc
    if not relative.parts:
        raise ValueError("Review product path must name a child of the output directory.")
    return relative.as_posix()


def _reader_read_bytes(root: Path, path: Path, *, maximum: int, reader: _BoundedReader | None) -> bytes:
    if reader is not None:
        return reader.read_bytes(_relative(root, path), max_bytes=maximum)
    try:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size > maximum:
            raise ValueError("Review product input exceeds its bounded read budget.")
        with path.open("rb") as stream:
            payload = stream.read(maximum + 1)
        if len(payload) > maximum:
            raise ValueError("Review product input exceeds its bounded read budget.")
        return payload
    except OSError as exc:
        raise FileNotFoundError(path) from exc


def _entry_is_directory(root: Path, path: Path, *, reader: _BoundedReader | None) -> bool:
    if path == root:
        return root.is_dir() and not root.is_symlink()
    try:
        if reader is not None:
            return stat.S_ISDIR(reader.entry_stat(_relative(root, path)).st_mode)
        return path.is_dir() and not path.is_symlink()
    except (FileNotFoundError, NotADirectoryError, OSError, SecureReadError, ValueError):
        return False


def _entry_size(root: Path, path: Path, *, maximum: int, reader: _BoundedReader | None) -> int | None:
    try:
        if reader is not None:
            metadata = reader.entry_stat(_relative(root, path))
            if not stat.S_ISREG(metadata.st_mode) or int(metadata.st_size) > maximum:
                return None
            return int(metadata.st_size)
        if path.is_symlink() or not path.is_file():
            return None
        size = int(path.stat().st_size)
        return size if size <= maximum else None
    except (FileNotFoundError, NotADirectoryError, OSError, SecureReadError, ValueError):
        return None


def _entry_is_file(root: Path, path: Path, *, reader: _BoundedReader | None) -> bool:
    return _entry_size(root, path, maximum=MAX_MANIFEST_BYTES, reader=reader) is not None


def _read_json(
    root: Path,
    path: Path,
    *,
    maximum: int,
    reader: _BoundedReader | None = None,
) -> dict[str, Any] | None:
    try:
        value = json.loads(_reader_read_bytes(root, path, maximum=maximum, reader=reader).decode("utf-8"))
    except (FileNotFoundError, NotADirectoryError, OSError, SecureReadError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _read_json_record(
    root: Path,
    path: Path,
    *,
    maximum: int,
    reader: _BoundedReader | None,
) -> tuple[dict[str, Any] | None, dict[str, int | str] | None]:
    try:
        payload = _reader_read_bytes(root, path, maximum=maximum, reader=reader)
        value = json.loads(payload.decode("utf-8"))
    except (FileNotFoundError, NotADirectoryError, OSError, SecureReadError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, None
    if not isinstance(value, Mapping):
        return None, None
    return dict(value), {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _within(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except (OSError, ValueError):
        return False
    return True


def _resolve_path(root: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        return None
    candidate = Path(value)
    # Producers can persist either a workspace-relative output path or a
    # path relative to the run. Prefer the former only if it is inside root.
    options = [candidate] if candidate.is_absolute() else [Path.cwd() / candidate, root / candidate]
    for option in options:
        try:
            resolved = Path(os.path.abspath(option))
        except OSError:
            continue
        if _within(root, resolved):
            return resolved
    return None


def _review_database(root, *, protected, workspace):
    """Read the manifest identity and OD table inventory from one snapshot."""
    try:
        with ExitStack() as stack:
            if workspace is None:
                workspace = stack.enter_context(ReviewWorkspace.open(root, protected=protected))
            stack.enter_context(workspace.frozen_query_batch())
            tables = set(workspace.tables())
            identity = workspace.evidence_identity()
            parent = {"available": True, "identity": identity}
            if "run_metadata" in tables:
                rows = workspace.query(
                    "SELECT run_id, scenario_name, config_sha256, review_schema_version FROM run_metadata LIMIT 2",
                    max_rows=2,
                ).rows
                if len(rows) == 1:
                    parent.update(rows[0])
            return parent, _standalone_review_product(tables, identity)
    except ReviewStoreNotFoundError:
        return {"available": False, "reason": "parent_review_store_missing"}, None
    except (OSError, ValueError, sqlite3.Error) as exc:
        return {"available": False, "reason": f"parent_review_store_unavailable:{type(exc).__name__}"}, None


def _identity_status(manifest: Mapping[str, Any], parent: Mapping[str, Any]) -> dict[str, Any]:
    parent_identity = dict(parent.get("identity", {}) or {})
    source_run_id = manifest.get("source_run_id")
    source_db_sha = manifest.get("source_database_sha256")
    source_config_sha = manifest.get("source_config_sha256")
    run_id_available = bool(source_run_id and parent.get("run_id"))
    database_available = bool(source_db_sha and parent_identity.get("sha256"))
    config_available = bool(source_config_sha and parent.get("config_sha256"))
    run_id_match = bool(run_id_available and source_run_id == parent.get("run_id"))
    database_match = bool(database_available and source_db_sha == parent_identity.get("sha256"))
    config_match = bool(config_available and source_config_sha == parent.get("config_sha256"))
    if run_id_match and database_match and config_available and config_match:
        disposition = "matches"
    elif (
        (run_id_available and not run_id_match)
        or (database_available and not database_match)
        or (config_available and not config_match)
    ):
        disposition = "mismatch"
    elif source_run_id or source_db_sha:
        disposition = "unavailable"
    else:
        disposition = "unavailable"
    return {
        "disposition": disposition,
        "source_run_id": source_run_id,
        "source_database_sha256": source_db_sha,
        "source_config_sha256": source_config_sha,
        "run_id_matches": run_id_match,
        "database_sha256_matches": database_match,
        "config_sha256_matches": config_match,
    }


def _product_record(
    *,
    root: Path,
    product_dir: Path,
    manifest_path: Path,
    product_kind: str,
    database_name: str,
    parent: Mapping[str, Any],
    reader: _BoundedReader | None,
) -> dict[str, Any] | None:
    manifest, manifest_record = _read_json_record(
        root, manifest_path, maximum=MAX_MANIFEST_BYTES, reader=reader,
    )
    if manifest is None or manifest_record is None:
        return None
    is_quality = product_kind == "imaging_quality"
    schema = "oel.imaging-quality-intervals.v1" if is_quality else "oel.imaging.review.v1"
    if manifest.get("schema") != schema or manifest.get("schema_version") != 1:
        return None
    analysis_id = manifest.get("analysis_id")
    if not isinstance(analysis_id, str) or not 0 < len(analysis_id) <= 256:
        return None
    # Copy bounded identifiers only. The manifest may also contain arbitrary
    # producer metadata. Its file digest binds that content without embedding it.
    receipt = {"schema": schema, "schema_version": 1, "analysis_id": analysis_id}
    for key in ("manifest_sha256", "database_sha256", "source_database_sha256",
                "source_config_sha256", "product_content_sha256", "request_sha256"):
        value = manifest.get(key)
        if value is None and key not in {"manifest_sha256", "database_sha256"}:
            continue
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            return None
        receipt[key] = value
    for key in ("source_run_id", "model_version"):
        value = manifest.get(key)
        if not isinstance(value, str) or not 0 < len(value) <= 256:
            return None
        receipt[key] = value
    database = product_dir / database_name
    size = _entry_size(root, database, maximum=MAX_DATABASE_BYTES, reader=reader)
    if size is None:
        return None
    route = {
        "python_api": "sim.review.query_imaging_intervals" if is_quality else "sim.review.query_imaging",
        "mcp_tool": "oel.query_imaging_intervals.v1" if is_quality else "oel.review_imaging.v1",
        "cli": (
            "python -m sim.review imaging quality-query <product-dir>"
            if is_quality else "python -m sim.review imaging query <product-dir> --request-file <request.json>"
        ),
    }
    return {
        "product_kind": product_kind,
        "analysis_id": analysis_id,
        "product_dir": product_dir.relative_to(root).as_posix(),
        "manifest_path": manifest_path.relative_to(root).as_posix(),
        "database_path": database.relative_to(root).as_posix(),
        "manifest_sha256": receipt["manifest_sha256"],
        "database_sha256": receipt["database_sha256"],
        "manifest_file_sha256": manifest_record["sha256"],
        "database_bytes": size,
        "integrity_disposition": "declared",
        "verification_route": "Use the typed query to verify the product manifest, database and analysis identity.",
        "manifest_receipt": receipt,
        "source_identity": _identity_status(receipt, parent),
        "query_route": route,
    }


def _imaging_products(
    root: Path,
    summary: Mapping[str, Any],
    parent: Mapping[str, Any],
    *,
    reader: _BoundedReader | None,
) -> tuple[list[dict[str, Any]], bool]:
    candidates: list[tuple[Path, Path, str, str]] = []
    limit_reached = False
    raw_declared = summary.get("imaging", [])
    if isinstance(raw_declared, (list, tuple)):
        if len(raw_declared) > MAX_DISCOVERY_ENTRIES:
            limit_reached = True
        declared = [item for item in raw_declared[:MAX_DISCOVERY_ENTRIES] if isinstance(item, Mapping)]
    else:
        declared = []
    raw_orbital = summary.get("orbital_analysis", {})
    orbital = dict(raw_orbital) if isinstance(raw_orbital, Mapping) else {}
    raw_orbital_imaging = orbital.get("imaging", [])
    if isinstance(raw_orbital_imaging, (list, tuple)):
        if len(raw_orbital_imaging) > MAX_DISCOVERY_ENTRIES:
            limit_reached = True
        declared.extend(item for item in raw_orbital_imaging[:MAX_DISCOVERY_ENTRIES] if isinstance(item, Mapping))

    # `--products <product-dir>` is also a supported direct inspection path.
    # Check the exact supplied root, but do not recurse into arbitrary children.
    for manifest_name, (kind, database_name) in _PRODUCT_MANIFESTS.items():
        manifest_path = root / manifest_name
        if _entry_is_file(root, manifest_path, reader=reader):
            candidates.append((root, manifest_path, kind, database_name))

    for item in declared:
        row = dict(item or {})
        product_dir = _resolve_path(root, row.get("product_dir") or row.get("evidence_product_dir"))
        analysis_id = str(row.get("analysis_id") or "").strip()
        fallback_dirs = []
        if analysis_id and "/" not in analysis_id and "\\" not in analysis_id:
            fallback_dirs = [
                root / "imaging" / analysis_id,
                root / "orbital_analysis" / "imaging" / analysis_id,
                root / "imaging-intervals" / analysis_id,
                root / "orbital_analysis" / "imaging-intervals" / analysis_id,
            ]
        if product_dir is None or not _entry_is_directory(root, product_dir, reader=reader):
            product_dir = next(
                (candidate for candidate in fallback_dirs if _entry_is_directory(root, candidate, reader=reader)),
                None,
            )
        if product_dir is None:
            continue
        manifest_path = product_dir / "imaging_manifest.json"
        if _entry_is_file(root, manifest_path, reader=reader):
            candidates.append((product_dir, manifest_path, "imaging", "imaging_review.sqlite"))
        quality_path = product_dir / "quality_manifest.json"
        if _entry_is_file(root, quality_path, reader=reader):
            candidates.append((product_dir, quality_path, "imaging_quality", "quality_review.sqlite"))
    for imaging_root in (root / "imaging", root / "orbital_analysis" / "imaging",
                        root / "imaging-intervals", root / "orbital_analysis" / "imaging-intervals"):
        if not _entry_is_directory(root, imaging_root, reader=reader):
            continue
        limit = MAX_DISCOVERY_ENTRIES + 1
        if reader is not None:
            names = reader.list_names(_relative(root, imaging_root), max_entries=limit)
        else:
            with os.scandir(imaging_root) as entries:
                names = sorted(entry.name for entry in islice(entries, limit))
        if len(names) > MAX_DISCOVERY_ENTRIES:
            limit_reached = True
            names = names[:MAX_DISCOVERY_ENTRIES]
        for name in names:
            product_dir = imaging_root / name
            if not _entry_is_directory(root, product_dir, reader=reader):
                continue
            for name, (kind, database_name) in _PRODUCT_MANIFESTS.items():
                manifest_path = product_dir / name
                if _entry_is_file(root, manifest_path, reader=reader):
                    candidates.append((product_dir, manifest_path, kind, database_name))
    # Deduplicate before applying the bounded manifest read cap.  A run
    # summary commonly names the same product more than once (for example via
    # both `imaging` and `orbital_analysis.imaging`).
    unique_candidates: list[tuple[Path, Path, str, str]] = []
    seen: set[tuple[str, Path]] = set()
    for candidate in candidates:
        key = (candidate[2], candidate[1])
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)
    if len(unique_candidates) > MAX_DISCOVERY_MANIFESTS:
        limit_reached = True
    result: list[dict[str, Any]] = []
    for product_dir, manifest_path, kind, database_name in unique_candidates[:MAX_DISCOVERY_MANIFESTS]:
        record = _product_record(
            root=root, product_dir=product_dir, manifest_path=manifest_path,
            product_kind=kind, database_name=database_name, parent=parent, reader=reader,
        )
        if record is not None:
            result.append(record)
    return result, limit_reached


def _standalone_review_product(tables: set[str], identity: Mapping[str, Any]) -> dict[str, Any] | None:
    kinds = sorted({kind for table, kind in _OD_TABLE_KINDS.items() if table in tables})
    if not kinds:
        return None
    return {
        "product_kind": kinds[0] if len(kinds) == 1 else "orbit_determination",
        "product_kinds": kinds,
        "database_path": "review/run.sqlite",
        "database_sha256": identity.get("sha256"),
        "database_bytes": identity.get("size_bytes"),
        "integrity_disposition": "parent_review_store",
        "table_names": sorted(table for table in tables if table in _OD_TABLE_KINDS),
        "source_identity": {
            "disposition": "parent_review_store" if identity else "unavailable",
            "database_sha256": identity.get("sha256"),
        },
        "query_route": {
            "python_api": "sim.review.ReviewWorkspace.query",
            "mcp_tool": "oel.query_review.v1",
            "cli": "python -m sim.review <output-dir> --list-saved-queries --json",
        },
    }


def _safe_reference(root: Path, value: Any) -> str | None:
    path = _resolve_path(root, value)
    if path is None:
        return None
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return None


def _manifest_receipt(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Keep standalone receipts useful without exposing embedded local paths."""

    keys = (
        "schema", "schema_version", "kind", "status", "workflow", "dataset_id",
        "manifest_fingerprint_sha256", "problem_sha256", "result_sha256", "solution_id",
        "fingerprint_sha256", "quality_state", "claim_level", "measurement_count",
        "object_id", "station_id", "ogp_regime", "propagator_name", "verdict",
    )
    return {
        key: value for key in keys if (value := manifest.get(key)) is not None
        and (type(value) is int or (isinstance(value, str) and len(value) <= 256))
    }


def _is_digest(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    candidate = value.strip().lower()
    return len(candidate) == 64 and all(character in "0123456789abcdef" for character in candidate)


def _od_manifest_matches(manifest: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Require the owning producer's tag and identifying receipt fields."""

    for field, expected in dict(spec.get("equals", {}) or {}).items():
        if manifest.get(field) != expected:
            return False
    for field in tuple(spec.get("text_fields", ()) or ()):
        value = manifest.get(field)
        if not isinstance(value, str) or not value.strip():
            return False
    for field in tuple(spec.get("digest_fields", ()) or ()):
        if not _is_digest(manifest.get(field)):
            return False
    for field in tuple(spec.get("list_fields", ()) or ()):
        if not isinstance(manifest.get(field), list):
            return False
    for field in tuple(spec.get("nonnegative_int_fields", ()) or ()):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False
    return True


def _standalone_manifest_products(
    root: Path,
    *,
    reader: _BoundedReader | None,
    max_products: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Discover bounded OD evidence manifests even without a parent SQLite DB."""

    result: list[dict[str, Any]] = []
    if max_products <= 0:
        return result, False
    limit = min(int(max_products), MAX_PRODUCTS)
    limit_reached = len(_OD_MANIFEST_KINDS) > MAX_DISCOVERY_MANIFESTS
    for name, spec in list(_OD_MANIFEST_KINDS.items())[:MAX_DISCOVERY_MANIFESTS]:
        manifest_path = root / name
        if not _entry_is_file(root, manifest_path, reader=reader):
            continue
        manifest, record = _read_json_record(
            root, manifest_path, maximum=MAX_MANIFEST_BYTES, reader=reader,
        )
        if manifest is None or record is None:
            continue
        if not _od_manifest_matches(manifest, spec):
            continue
        if len(result) >= limit:
            limit_reached = True
            continue
        result.append(
            {
                "product_kind": spec["product_kind"],
                "manifest_path": name,
                "manifest_sha256": record.get("sha256"),
                "manifest_bytes": int(record.get("bytes", 0)),
                "integrity_disposition": "declared",
                "manifest_receipt": _manifest_receipt(manifest),
                "query_route": {
                    "python_api": "sim.review.discover_review_products",
                    "mcp_tool": "oel.inspect_run.v1",
                    "cli": "python -m sim.review --products <output-dir>",
                },
                "manifest_relative_path": name,
                "replay_route": (
                    "Use the producer-owned read-only inspection or replay API for this "
                    "manifest; product discovery does not execute or validate it."
                ),
                "source_identity": {"disposition": "standalone_manifest"},
            }
        )
    return result, limit_reached


def _analysis_product_records(
    root: Path,
    *,
    reader: _BoundedReader | None,
    max_products: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Route one standalone output directory through exact manifest readers."""

    if max_products <= 0:
        return [], False
    result: list[dict[str, Any]] = []
    limit_reached = False
    if not _entry_is_directory(root, root, reader=reader):
        return result, limit_reached
    # SecureReadRoot canonicalizes the macOS /var compatibility alias. Use
    # its retained logical root for the producer adapter so the adapter's
    # provenance check does not compare equivalent aliases as different roots.
    product_root = Path(getattr(reader, "path", root)) if reader is not None else root
    for kind in _ANALYSIS_PRODUCT_KINDS:
        try:
            record = discover_analysis_product(product_root, kind, reader=reader)
        except (OSError, ValueError, SecureReadError):
            record = None
        if record is not None:
            if len(result) >= max_products:
                limit_reached = True
            else:
                result.append(record)
    return result, limit_reached


def _workflow_product(
    root: Path,
    *,
    reader: _BoundedReader | None,
) -> dict[str, Any] | None:
    manifest_path = root / "review" / "workflow_manifest.json"
    manifest, manifest_record = _read_json_record(
        root, manifest_path, maximum=MAX_MANIFEST_BYTES, reader=reader,
    )
    if manifest is None or manifest_record is None:
        return None
    if not isinstance(manifest.get("workflow_type"), str) or not manifest["workflow_type"]:
        return None
    queries = manifest.get("recommended_queries", [])
    order = manifest.get("recommended_review_order", [])
    artifacts = manifest.get("artifacts", [])
    if not all(isinstance(items, list) for items in (queries, order, artifacts)):
        return None
    recommended = []
    for item in queries[:32]:
        name = item.get("name") if isinstance(item, Mapping) else item
        if isinstance(name, str) and name:
            recommended.append(name[:512])
    artifact_rows = []
    for item in artifacts[:MAX_DISCOVERY_ENTRIES]:
        if not isinstance(item, Mapping):
            continue
        row = {}
        for key in ("artifact_key", "artifact_type", "artifact_id", "kind", "role", "status"):
            if isinstance(item.get(key), str):
                row[key] = item[key][:512]
            elif isinstance(item.get(key), (int, float, bool)):
                row[key] = item[key]
        relative = _safe_reference(root, item.get("path") or item.get("relative_path"))
        if relative is not None:
            row["relative_path"] = relative
        if row:
            artifact_rows.append(row)
    record: dict[str, Any] = {
        "product_kind": "workflow_review",
        "workflow_type": str(manifest.get("workflow_type") or "workflow"),
        "status": str(manifest.get("status") or ""),
        "manifest_path": "review/workflow_manifest.json",
        "manifest_sha256": manifest_record.get("sha256"),
        "integrity_disposition": "declared",
        "database_path": _safe_reference(root, manifest.get("sqlite")),
        "saved_views_path": _safe_reference(root, manifest.get("saved_views_json")),
        "recommended_queries": recommended,
        "saved_query_names": [q.name for q in workflow_view_queries(queries[:32])],
        "recommended_review_order": [name[:512] for name in order[:32] if isinstance(name, str)],
        "manifest_details_truncated": len(queries) > 32 or len(order) > 32 or len(artifacts) > MAX_DISCOVERY_ENTRIES,
        "artifacts": artifact_rows,
        "query_route": {
            "python_api": "sim.review.load_workflow_manifest",
            "cli": "python -m sim.review <output-dir> --manifest",
            "mcp_tool": "oel.inspect_run.v1",
        },
        "saved_query_route": {
            "python_api": "sim.review.get_saved_review_query(name, workspace=workspace)",
            "cli": "python -m sim.review <output-dir> --saved-query <name>",
            "mcp_tool": "oel.inspect_run.v1",
            "note": "Named workflow views execute only through the bound read-only review workspace.",
        },
    }
    return record


def discover_review_products(
    output_dir: str | Path,
    *,
    protected: bool | None = None,
    max_products: int = MAX_PRODUCTS,
    workspace: ReviewWorkspace | None = None,
    reader: _BoundedReader | None = None,
) -> dict[str, Any]:
    """Discover immutable derived and standalone review products for a run."""

    root = Path(output_dir).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    root = Path(os.path.abspath(root))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Review product discovery requires a real output directory.")
    use_protected = secure_read_primitives_available() if protected is None else bool(protected)
    owned_reader: SecureReadRoot | None = None
    reader_root = getattr(reader, "path", None)
    if reader_root is not None and not root.samefile(reader_root):
        raise ValueError("Review product discovery reader is bound to a different output directory.")
    if workspace is not None:
        if not root.samefile(workspace.output_dir):
            raise ValueError("Review product discovery workspace is bound to a different output directory.")
        if protected is None:
            use_protected = workspace.source_output_reader is not None
        if use_protected and workspace.source_output_reader is None:
            raise ValueError("Protected review product discovery requires the workspace's bound output reader.")
        if workspace.source_output_reader is not None:
            reader = workspace.source_output_reader
    if use_protected and reader is None:
        if not secure_read_primitives_available():
            raise ValueError("Protected review product discovery is unavailable on this host.")
        try:
            owned_reader = SecureReadRoot.open(root, approved_roots=(root.parent,))
            reader = owned_reader
        except (OSError, SecureReadError) as exc:
            raise ValueError("Review product output namespace could not be opened securely.") from exc
    try:
        effective_limit = max(0, min(int(max_products), MAX_PRODUCTS))
        parent, standalone = _review_database(root, protected=use_protected, workspace=workspace)
        summary = _read_json(root, root / "master_run_summary.json", maximum=MAX_SUMMARY_BYTES, reader=reader) or {}
        products, imaging_limited = _imaging_products(root, summary, parent, reader=reader)
        limit_reasons: list[str] = []
        if imaging_limited:
            limit_reasons.append("imaging_candidate_limit")
        candidate_products = list(products)
        if standalone is not None:
            candidate_products.append(standalone)
        standalone_manifests, manifests_limited = _standalone_manifest_products(
            root,
            reader=reader,
            max_products=MAX_PRODUCTS,
        )
        if manifests_limited:
            limit_reasons.append("standalone_manifest_limit")
        candidate_products.extend(standalone_manifests)
        analysis_products, analysis_limited = _analysis_product_records(
            root,
            reader=reader,
            max_products=MAX_PRODUCTS,
        )
        if analysis_limited:
            limit_reasons.append("analysis_product_limit")
        candidate_products.extend(analysis_products)
        workflow = _workflow_product(root, reader=reader)
        if workflow is not None:
            candidate_products.append(workflow)
            if workflow.get("manifest_details_truncated"):
                limit_reasons.append("workflow_manifest_detail_limit")

        # Deduplicate before applying the public product cap.  Repeated
        # summary entries and the parent/standalone routes can describe the
        # same immutable product; counting them against the cap would make a
        # complete bounded inventory look truncated.
        unique_products: list[dict[str, Any]] = []
        seen_products: set[tuple[str, str, str]] = set()
        for item in candidate_products:
            kind = str(item.get("product_kind") or "")
            manifest_path = str(item.get("manifest_path") or item.get("manifest_relative_path") or "")
            database_path = str(item.get("database_path") or "")
            product_dir = str(item.get("product_dir") or "")
            key = (kind, manifest_path or database_path, product_dir)
            if key in seen_products:
                continue
            seen_products.add(key)
            unique_products.append(item)
        if len(unique_products) > effective_limit:
            limit_reasons.append("product_limit")
        limit_reached = bool(limit_reasons)
        products = unique_products[:effective_limit]
        return {
            "schema": DISCOVERY_SCHEMA,
            "output_dir": str(root),
            "source": parent,
            "products": products,
            "product_count": len(products),
            "max_products": effective_limit,
            "limit_reached": limit_reached,
            "truncated": limit_reached,
            "inventory_complete": not limit_reached,
            "limit_reasons": limit_reasons,
        }
    finally:
        if owned_reader is not None:
            owned_reader.close()


__all__ = ["DISCOVERY_SCHEMA", "discover_review_products"]

"""Create an explicitly partial, queryable excerpt of one completed run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import tempfile
from contextlib import closing
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from sim.review.legacy_slice_scope import recover_slice_participants
from sim.review.workspace import ReviewWorkspace

SLICE_SCHEMA = "oel.single_run_review_slice.v1"
SLICE_DATABASE = "review_slice.sqlite"
SLICE_MANIFEST = "slice_manifest.json"
FAMILIES = frozenset({"state", "relative", "control", "fsw", "access", "events", "global_metrics"})

_TABLE_FAMILY = {
    "time_samples": "state", "object_state": "state", "object_state_covariance": "state",
    "covariance_state": "state",
    "object_orbital_elements": "state", "attitude_error": "state",
    "rocket_metrics": "state", "reentry_metrics": "state", "aerodynamic_heating": "state",
    "knowledge_state": "state", "knowledge_measurements": "state",
    "object_belief": "state", "torque": "control",
    "rocket_landing_contacts": "state", "rocket_landing_limit_checks": "state",
    "rocket_landing_legs": "state",
    "spacecraft_thermal_faces": "state", "spacecraft_thermal_nodes": "state", "spacecraft_resources": "state",
    "resource_events": "events", "resource_loads": "state", "resource_limits": "state",
    "resource_activities": "events", "resource_link_flows": "state",
    "planetary_state": "state", "planetary_attitude": "state",
    "earth_planet_acceleration": "state",
    "additional_gravity_acceleration": "state",
    "relative_state": "relative",
    "relative_covariance": "relative", "conjunction_screening": "relative",
    "docking_samples": "relative",
    "thrust": "control", "planetary_thrust": "control", "impulsive_maneuvers": "control",
    "controller_decisions": "control", "mission_modes": "control",
    "mission_transitions": "control", "command_gates": "control",
    "fsw_invocations": "fsw", "fsw_input_events": "fsw", "fsw_load_events": "fsw",
    "fsw_objectives": "fsw", "fsw_task_timing": "fsw", "actuator_commands": "fsw",
    "actuator_command_receipts": "fsw", "actuator_realization": "fsw",
    "actuator_device_state": "fsw", "fsw_diagnostics": "fsw",
    "fsw_diagnostic_fields": "fsw", "safety_requirement_evidence": "fsw",
    "fsw_snapshots": "fsw",
    "ground_access": "access", "ground_access_windows": "access",
    "ground_segment_state": "access", "ground_segment_contacts": "access",
    "ground_segment_packets": "access",
    "events": "events", "metrics": "global_metrics",
    "coverage_summary": "access", "coverage_samples": "access", "coverage_intervals": "access",
    "coverage_transitions": "access", "link_summary": "access", "link_samples": "access",
    "link_windows": "access", "link_transitions": "access",
    "access_chain_summary": "access", "access_chain_windows": "access",
    "access_chain_segments": "access", "access_chain_ranked_samples": "access",
    "game_input_events": "fsw", "game_observer_samples": "events", "game_scoring_events": "events",
    "mission_recovery_summary": "global_metrics", "mission_recovery_elements": "global_metrics",
    "mission_recovery_candidates": "global_metrics", "mission_recovery_burns": "global_metrics",
    "mission_recovery_candidate_elements": "global_metrics",
    "artifacts": None,
}
_METADATA_TABLES = frozenset({
    "run_metadata", "objects", "frame_provenance", "object_propagation",
    "object_initialization", "object_state_frame", "time_samples",
    "earth_planet_environment", "additional_gravity_environment", "planetary_environment",
})
_FSW_INVOCATION_CHILDREN = frozenset({
    "fsw_input_events", "fsw_load_events", "fsw_objectives", "fsw_task_timing",
    "actuator_commands", "fsw_diagnostics", "fsw_diagnostic_fields",
    "safety_requirement_evidence", "fsw_snapshots", "game_input_events",
})

_ANALYSIS_SCOPE_TABLES = {
    "coverage_samples": ("coverage_summary", "source_object_id"),
    "coverage_intervals": ("coverage_summary", "source_object_id"),
    "coverage_transitions": ("coverage_summary", "source_object_id"),
    "link_samples": ("link_summary", "endpoint_object_id"),
    "link_windows": ("link_summary", "endpoint_object_id"),
    "link_transitions": ("link_summary", "endpoint_object_id"),
    "mission_recovery_burns": ("mission_recovery_candidates", "candidate_id"),
    "rocket_landing_limit_checks": ("rocket_landing_contacts", "landing_event"),
    "rocket_landing_legs": ("rocket_landing_contacts", "landing_event"),
}
_FULL_RUN_FACT_TABLES = frozenset({
    "metrics",
    "coverage_summary", "link_summary", "access_chain_summary",
    "mission_recovery_summary", "mission_recovery_elements",
    "mission_recovery_candidates", "mission_recovery_candidate_elements",
})


def _link_object_predicate(
    prefix: str,
    ids: str,
    *,
    selected: tuple[str, ...],
    endpoint_columns: set[str],
) -> tuple[str, list[Any]]:
    """Return a participant predicate compatible with old link summaries."""

    tx = f"{prefix}.tx_object_id" if prefix else "tx_object_id"
    rx = f"{prefix}.rx_object_id" if prefix else "rx_object_id"
    if {"tx_endpoint_kind", "rx_endpoint_kind"} <= endpoint_columns:
        tx_kind = f"{prefix}.tx_endpoint_kind" if prefix else "tx_endpoint_kind"
        rx_kind = f"{prefix}.rx_endpoint_kind" if prefix else "rx_endpoint_kind"
        sql = (
            f"(({tx} IN {ids} AND (COALESCE({rx_kind}, 'spacecraft') = 'fixed_wgs84_site' "
            f"OR {rx} IN {ids})) OR ({rx} IN {ids} AND "
            f"(COALESCE({tx_kind}, 'spacecraft') = 'fixed_wgs84_site' OR {tx} IN {ids})))"
        )
        return sql, [*selected, *selected, *selected, *selected]
    # Older stores did not record endpoint kind. Treat both IDs as spacecraft
    # so a one-object slice cannot expose an unbound two-spacecraft link.
    return f"{tx} IN {ids} AND {rx} IN {ids}", [*selected, *selected]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_sha256(document: dict[str, Any]) -> str:
    payload = {key: value for key, value in document.items() if key != "manifest_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tables(connection: sqlite3.Connection) -> list[str]:
    return [str(row[0]) for row in connection.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )]


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")')}


def _register_chain_scope(
    connection: sqlite3.Connection, schema_columns: dict[str, set[str]], selected: Sequence[str],
) -> None:
    """Bind path membership to the original chain before any summary rows are deleted."""

    @lru_cache(maxsize=256)
    def participants(raw: str | None) -> frozenset[str]:
        if not isinstance(raw, str):
            return frozenset()
        try:
            values = json.loads(raw)
        except (ValueError, RecursionError):
            return frozenset()
        if not isinstance(values, list) or not all(isinstance(item, str) and item for item in values):
            return frozenset()
        return frozenset(values)

    chains: dict[str, frozenset[str]] = {}
    if {"analysis_id", "participant_object_ids_json"} <= schema_columns.get("access_chain_summary", set()):
        for chain, raw in connection.execute(
            "SELECT analysis_id, participant_object_ids_json FROM access_chain_summary"
        ):
            chains[chain] = participants(raw)
    selected_objects = frozenset(selected)

    def in_scope(chain: str, raw: str | None) -> bool:
        bound = participants(raw)
        return bool(bound and chain in chains and bound <= selected_objects and bound <= chains[chain])

    connection.create_function("chain_row_in_scope", 2, in_scope, deterministic=True)


def _row_counts(connection: sqlite3.Connection, tables: Sequence[str]) -> dict[str, int]:
    """Count each known table with bounded multi-count statements."""

    counts: dict[str, int] = {}
    for offset in range(0, len(tables), 128):
        chunk = tables[offset:offset + 128]
        query = "SELECT " + ", ".join(
            f'(SELECT COUNT(*) FROM "{table}")' for table in chunk
        )
        counts.update(zip(chunk, connection.execute(query).fetchone()))
    return counts


def _object_predicate(
    table: str,
    columns: set[str],
    selected: tuple[str, ...],
    *,
    schema_columns: dict[str, set[str]] | None = None,
) -> tuple[str, list[Any]]:
    if not selected:
        return "1", []
    ids = "(" + ",".join("?" for _ in selected) + ")"
    if table.startswith("access_chain_"):
        if {"analysis_id", "participant_object_ids_json"} <= columns:
            return "chain_row_in_scope(analysis_id, participant_object_ids_json)", []
        return "0", []
    if {"deputy_id", "chief_id"} <= columns:
        return f"deputy_id IN {ids} AND chief_id IN {ids}", [*selected, *selected]
    if {"observer_id", "target_id"} <= columns:
        return f"observer_id IN {ids} AND target_id IN {ids}", [*selected, *selected]
    if {"probe_id", "receiver_id"} <= columns:
        return f"probe_id IN {ids} AND receiver_id IN {ids}", [*selected, *selected]
    scope = _ANALYSIS_SCOPE_TABLES.get(table)
    if scope is not None and scope[1] == "landing_event":
        summary_table = scope[0]
        parent_columns = (schema_columns or {}).get(summary_table)
        if parent_columns is None:
            return "0", []
        return (
            f"EXISTS (SELECT 1 FROM {summary_table} AS scope "
            f"WHERE scope.object_id = \"{table}\".object_id "
            f"AND scope.event_index = \"{table}\".event_index "
            f"AND scope.object_id IN {ids})",
            list(selected),
        )
    if {"tx_object_id", "rx_object_id"} <= columns:
        return _link_object_predicate(
            "", ids, selected=selected, endpoint_columns=columns,
        )
    for name in ("object_id", "source_object_id"):
        if name in columns:
            return f"{name} IN {ids}", list(selected)
    if scope is not None:
        summary_table, endpoint_kind = scope
        parent_columns = (schema_columns or {}).get(summary_table)
        if parent_columns is None:
            # A legacy store may retain child rows after a parent table was
            # omitted. Exclude those rows instead of issuing invalid SQL.
            return "0", []
        if endpoint_kind == "source_object_id":
            return (
                f"EXISTS (SELECT 1 FROM {summary_table} AS scope "
                f"WHERE scope.analysis_id = \"{table}\".analysis_id "
                f"AND scope.source_object_id IN {ids})",
                list(selected),
            )
        if endpoint_kind == "candidate_id":
            # Candidate IDs have no index. Materialize the selected keys once
            # so SQLite can index them for all burns without changing the store.
            # Keep the parent on the left for legacy column collations.
            if sqlite3.sqlite_version_info >= (3, 35, 0):
                return (
                    "EXISTS (WITH retained AS MATERIALIZED ("
                    f"SELECT scope.candidate_id FROM {summary_table} AS scope "
                    f"WHERE scope.object_id IN {ids}) "
                    f'SELECT 1 FROM retained WHERE retained.candidate_id = "{table}".candidate_id)',
                    list(selected),
                )
            return (
                f"EXISTS (SELECT 1 FROM {summary_table} AS scope "
                f"WHERE scope.candidate_id = \"{table}\".candidate_id "
                f"AND scope.object_id IN {ids})",
                list(selected),
            )
        link_sql, link_values = _link_object_predicate(
            "scope", ids, selected=selected, endpoint_columns=parent_columns,
        )
        return (
            f"EXISTS (SELECT 1 FROM {summary_table} AS scope "
            f"WHERE scope.analysis_id = \"{table}\".analysis_id AND {link_sql})",
            link_values,
        )
    # Tables whose rows have no object identity cannot be safely retained in
    # an object-scoped slice. Keep them only when the caller selected the full
    # run by leaving object_ids empty.
    if table in {
        "coverage_summary", "link_summary", "docking_samples",
    }:
        return "0", []
    return "1", []


def _nanosecond_bounds(start: float, end: float) -> tuple[int, int]:
    # Preserve exact nanosecond endpoints as written in seconds. Binary
    # multiplication alone can put an exact endpoint just outside its window.
    return math.ceil(Decimal(str(start)).scaleb(9)), math.floor(Decimal(str(end)).scaleb(9))


def _time_predicate(
    table: str,
    columns: set[str],
    start: float,
    end: float,
    *,
    schema_columns: dict[str, set[str]] | None = None,
) -> tuple[str, list[Any]]:
    if table in {"coverage_transitions", "link_transitions"} and {
        "bracket_start_s", "bracket_end_s", "time_s",
    } <= columns:
        return (
            "((bracket_start_s <= ? AND bracket_end_s >= ?) "
            "OR (bracket_start_s IS NULL AND bracket_end_s IS NULL AND time_s >= ? AND time_s <= ?))",
            [end, start, start, end],
        )
    if table in {
        "ground_access_windows", "coverage_intervals", "link_windows", "access_chain_windows",
        "access_chain_segments",
    }:
        return "start_s <= ? AND end_s >= ?", [end, start]
    if table == "mission_recovery_burns":
        return "start_time_s <= ? AND start_time_s + duration_s >= ?", [end, start]
    if table in {"rocket_landing_limit_checks", "rocket_landing_legs"}:
        parent_columns = (schema_columns or {}).get("rocket_landing_contacts")
        if parent_columns is None:
            return "0", []
        return (
            f"EXISTS (SELECT 1 FROM rocket_landing_contacts AS parent "
            f"WHERE parent.object_id = \"{table}\".object_id "
            f"AND parent.event_index = \"{table}\".event_index "
            "AND (parent.time_s IS NULL OR (parent.time_s >= ? AND parent.time_s <= ?)))",
            [start, end],
        )
    if table == "mission_recovery_summary" and "assessment_time_s" in columns:
        return "assessment_time_s IS NULL OR assessment_time_s >= ? AND assessment_time_s <= ?", [start, end]
    if table == "conjunction_screening" and "time_of_closest_approach_s" in columns:
        return "time_of_closest_approach_s >= ? AND time_of_closest_approach_s <= ?", [start, end]
    if table == "access_chain_summary" and {"horizon_start_s", "horizon_end_s"} <= columns:
        return (
            "(horizon_start_s IS NULL OR horizon_start_s <= ?) "
            "AND (horizon_end_s IS NULL OR horizon_end_s >= ?)",
            [end, start],
        )
    if "time_s" in columns:
        return "time_s >= ? AND time_s <= ?", [start, end]
    if table in {"actuator_realization", "actuator_device_state"}:
        start_ns, end_ns = _nanosecond_bounds(start, end)
        overlap = "interval_start_ns <= ? AND interval_end_ns >= ?"
        if table == "actuator_realization":
            return overlap, [end_ns, start_ns]
        # Device fields belong to the realization interval, even when it
        # started before the slice. Match full keys in one parent scan.
        parent = (schema_columns or {}).get("actuator_realization", set())
        keys = {"object_id", "actuator_id", "interval_start_ns"}
        if keys <= columns and (keys | {"interval_end_ns"}) <= parent:
            return (
                "(object_id, actuator_id, interval_start_ns) IN ("
                "SELECT object_id, actuator_id, interval_start_ns "
                f"FROM actuator_realization WHERE {overlap})",
                [end_ns, start_ns],
            )
    if "time_ns" in columns:
        return "time_ns >= ? AND time_ns <= ?", list(_nanosecond_bounds(start, end))
    for name in ("invocation_time_ns", "delivery_time_ns", "received_time_ns", "interval_start_ns"):
        if name in columns:
            return f"{name} >= ? AND {name} <= ?", list(_nanosecond_bounds(start, end))
    return "1", []


def create_review_slice(
    source: str | Path,
    destination: str | Path,
    *,
    start_s: float,
    end_s: float,
    object_ids: Sequence[str] = (),
    families: Sequence[str] = ("state", "relative", "control", "events"),
    staging_parent: str | Path | None = None,
) -> dict[str, Any]:
    """Write a new slice directory; never modify or replace the source run."""

    start, end = float(start_s), float(end_s)
    if not math.isfinite(start) or not math.isfinite(end) or start > end:
        raise ValueError("Slice time bounds must be finite and start_s <= end_s.")
    selected = tuple(sorted(set(map(str, object_ids))))
    chosen = tuple(sorted(set(map(str, families))))
    if any(not value for value in selected) or not chosen or not set(chosen) <= FAMILIES:
        raise ValueError(f"Slice objects must be non-empty and families must be selected from {sorted(FAMILIES)}.")
    target = Path(destination).expanduser()
    if target.exists() or target.is_symlink():
        raise FileExistsError("Review slice destination must be new.")
    target = target.resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError("Review slice destination parent does not exist.")

    temporary_parent = (
        target.parent
        if staging_parent is None
        else Path(staging_parent).expanduser().absolute()
    )
    current = temporary_parent
    components: list[Path] = []
    while True:
        components.append(current)
        if current.parent == current:
            break
        current = current.parent
    for component in reversed(components):
        if component.is_symlink():
            raise ValueError(f"Review slice staging path cannot contain symbolic links: {component}")
    if not temporary_parent.is_dir():
        raise FileNotFoundError("Review slice staging parent does not exist.")
    temporary_parent = temporary_parent.resolve(strict=True)
    if temporary_parent.stat().st_dev != target.parent.stat().st_dev:
        raise ValueError("Review slice staging and destination must share a filesystem.")

    with ReviewWorkspace.open(source) as workspace:
        logical = workspace.logical_db_path
        if logical.resolve() == target or logical.name != "run.sqlite":
            raise ValueError("A review slice requires a complete single-run review/run.sqlite source.")
        source_identity = workspace.evidence_identity()
        with closing(workspace._connect(integrity=True)) as original:
            quick_check = original.execute("PRAGMA quick_check").fetchone()
            if quick_check is None or quick_check[0] != "ok":
                raise ValueError("Source review store failed SQLite quick_check.")
            tables = _tables(original)
            unsupported_schema = original.execute(
                "SELECT name, type FROM sqlite_schema WHERE type IN ('view', 'trigger') LIMIT 1"
            ).fetchone()
            if unsupported_schema is not None:
                raise ValueError(f"Review slice does not support source views or triggers: {unsupported_schema!r}")
            unknown = set(tables) - set(_TABLE_FAMILY) - _METADATA_TABLES
            if unknown or "run_metadata" not in tables or "time_samples" not in tables:
                raise ValueError(f"Unsupported single-run review table inventory: {sorted(unknown)}")
            if original.execute("SELECT COUNT(*) FROM run_metadata").fetchone()[0] != 1:
                raise ValueError("Slice source must contain exactly one run_metadata row.")
            run_id, config_sha = original.execute(
                "SELECT run_id, config_sha256 FROM run_metadata"
            ).fetchone()
            bounds = original.execute("SELECT MIN(time_s), MAX(time_s) FROM time_samples").fetchone()
            if bounds[0] is None or start < bounds[0] or end > bounds[1]:
                raise ValueError(f"Slice window must lie within sampled run bounds {bounds!r}.")
            available = {str(row[0]) for row in original.execute("SELECT object_id FROM objects")}
            if not set(selected) <= available:
                raise ValueError(f"Unknown slice object ids: {sorted(set(selected) - available)}")
            before = _row_counts(original, tables)

            with tempfile.TemporaryDirectory(prefix=f".{target.name}.", dir=temporary_parent) as temporary:
                staged = Path(temporary) / target.name
                staged.mkdir()
                database = staged / SLICE_DATABASE
                with closing(sqlite3.connect(database)) as sliced:
                    original.backup(sliced)
                    if workspace.evidence_identity()["sha256"] != source_identity["sha256"]:
                        raise ValueError("Source review store changed while the slice was being created.")
                    schema_columns = {name: _columns(sliced, name) for name in tables}
                    if selected:
                        recover_slice_participants(sliced, schema_columns, chosen, available)
                    if selected and "access" in chosen:
                        _register_chain_scope(sliced, schema_columns, selected)
                    path_fields = ("output_dir", "config_path", "summary_json_path", "run_log_json_path")
                    clear_paths = [f"{name} = NULL" for name in path_fields if name in schema_columns["run_metadata"]]
                    if clear_paths:
                        sliced.execute("UPDATE run_metadata SET " + ", ".join(clear_paths))
                    # Older schemas can omit the FSW parent tables. Empty
                    # selections suppress any children with no retained parent.
                    sliced.execute("CREATE TEMP TABLE keep_fsw (object_id TEXT, invocation_id INTEGER)")
                    sliced.execute("CREATE TEMP TABLE keep_commands (object_id TEXT, command_source_id TEXT, "
                                   "command_boot_id TEXT, command_sequence INTEGER)")
                    if "fsw" in chosen and "fsw_invocations" in tables:
                        sliced.execute("INSERT INTO keep_fsw SELECT object_id, invocation_id FROM fsw_invocations "
                                       "WHERE invocation_time_ns BETWEEN ? AND ?", _nanosecond_bounds(start, end))
                        if selected:
                            ids = ",".join("?" for _ in selected)
                            sliced.execute(f"DELETE FROM keep_fsw WHERE object_id NOT IN ({ids})", selected)
                        # Every child row probes these temporary tables. Index the
                        # retained keys once instead of scanning for each probe.
                        sliced.execute("CREATE INDEX temp.keep_fsw_key ON keep_fsw (object_id, invocation_id)")
                        if "actuator_commands" in tables:
                            sliced.execute("INSERT INTO keep_commands SELECT object_id, command_source_id, "
                                           "command_boot_id, command_sequence FROM actuator_commands "
                                           "WHERE EXISTS (SELECT 1 FROM keep_fsw k WHERE k.object_id = actuator_commands.object_id "
                                           "AND k.invocation_id = actuator_commands.invocation_id)")
                            sliced.execute("CREATE INDEX temp.keep_commands_key ON keep_commands "
                                           "(object_id, command_source_id, command_boot_id, command_sequence)")
                    for table in tables:
                        if table == "run_metadata":
                            continue
                        family = _TABLE_FAMILY.get(table)
                        if table in _METADATA_TABLES:
                            family = "metadata"
                        if family is None or (family != "metadata" and family not in chosen):
                            sliced.execute(f'DELETE FROM "{table}"')
                            continue
                        columns = schema_columns[table]
                        object_sql, object_values = _object_predicate(
                            table, columns, selected, schema_columns=schema_columns,
                        )
                        if table == "metrics":
                            # This family explicitly carries full-run metrics.
                            object_sql, object_values = "1", []
                        time_sql, time_values = _time_predicate(
                            table, columns, start, end, schema_columns=schema_columns,
                        )
                        if table in _FSW_INVOCATION_CHILDREN or table == "fsw_invocations":
                            time_sql = ("EXISTS (SELECT 1 FROM keep_fsw k WHERE k.object_id = "
                                        f'"{table}".object_id AND k.invocation_id = "{table}".invocation_id)')
                            time_values = []
                        elif table == "actuator_command_receipts":
                            time_sql = ("EXISTS (SELECT 1 FROM keep_commands k WHERE k.object_id = "
                                        "actuator_command_receipts.object_id AND k.command_source_id = "
                                        "actuator_command_receipts.command_source_id AND k.command_boot_id = "
                                        "actuator_command_receipts.command_boot_id AND k.command_sequence = "
                                        "actuator_command_receipts.command_sequence)")
                            time_values = []
                        sliced.execute(f'DELETE FROM "{table}" WHERE (({object_sql}) AND ({time_sql})) IS NOT TRUE',
                                       [*object_values, *time_values])
                    sliced.commit()
                    sliced.execute("VACUUM")
                    if sliced.execute("PRAGMA quick_check").fetchone() != ("ok",):
                        raise ValueError("Sliced review database failed SQLite quick_check.")
                    after = _row_counts(sliced, tables)
                manifest = {
                    "schema": SLICE_SCHEMA,
                    "partial": True,
                    "read_only_review": True,
                    "continuation_eligible": False,
                    "source": {
                        "logical_path": "review/run.sqlite",
                        "sha256": source_identity["sha256"],
                        "bytes": source_identity["size_bytes"],
                        "run_id": run_id,
                        "config_sha256": config_sha,
                    },
                    "selection": {
                        "start_s": start, "end_s": end,
                        "object_ids": list(selected), "families": list(chosen),
                    },
                    "global_metadata_retained": True,
                    "global_metrics_retained": "global_metrics" in chosen,
                    "full_run_facts": {
                        "tables": sorted(
                            table for table in _FULL_RUN_FACT_TABLES
                            if table in tables and int(after.get(table, 0)) > 0
                        ),
                        "semantics": (
                            "These summary tables retain run-level facts. Their rows are not sample histories. "
                            "Rows with an object or analysis binding are filtered when the source schema permits it."
                        ),
                    },
                    "row_counts_before": before,
                    "row_counts_after": after,
                    "database": {"path": SLICE_DATABASE, "sha256": _sha256(database), "bytes": database.stat().st_size},
                }
                manifest["manifest_sha256"] = _manifest_sha256(manifest)
                (staged / SLICE_MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                staged.rename(target)
                return manifest


def verify_review_slice(path: str | Path) -> dict[str, Any]:
    """Verify the portable slice's self identity and database bytes."""
    directory = Path(path).expanduser().resolve(strict=True)
    manifest = json.loads((directory / SLICE_MANIFEST).read_text(encoding="utf-8"))
    database = directory / SLICE_DATABASE
    if (not isinstance(manifest, dict) or manifest.get("schema") != SLICE_SCHEMA
            or manifest.get("partial") is not True
            or manifest.get("manifest_sha256") != _manifest_sha256(manifest)):
        raise ValueError("Invalid review slice manifest.")
    declared = manifest.get("database")
    if (not isinstance(declared, dict) or declared.get("path") != SLICE_DATABASE
            or database.is_symlink() or database.stat().st_size != declared.get("bytes")
            or _sha256(database) != declared.get("sha256")):
        raise ValueError("Review slice database digest mismatch.")
    return manifest


def query_review_slice(path: str | Path, sql: str, *, max_rows: int = 1000) -> Any:
    """Query a verified slice without presenting it as a complete ReviewWorkspace."""

    from sim.review.workspace import _validate_select_sql

    manifest = verify_review_slice(path)
    directory = Path(path).expanduser().resolve(strict=True)
    database = directory / SLICE_DATABASE
    with ReviewWorkspace.open(database) as workspace:
        # Query the snapshot whose main file matches the manifest, never
        # unrecorded WAL changes or a replacement after the initial check.
        record = workspace.source_db_record()
        if workspace.has_live_wal() or record["sha256"] != manifest["database"]["sha256"]:
            raise ValueError("Review slice database digest mismatch.")
        return workspace.query(_validate_select_sql(sql), max_rows=max_rows)


def main(argv: list[str] | None = None) -> int:
    from sim.review.precision import add_precision_arguments, format_query_rows, parse_column_places

    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    create = command.add_parser("create", help="Create a partial single-run review artifact.")
    create.add_argument("source")
    create.add_argument("destination")
    create.add_argument("--start-s", type=float, required=True)
    create.add_argument("--end-s", type=float, required=True)
    create.add_argument("--object", action="append", default=[])
    create.add_argument("--family", action="append", choices=sorted(FAMILIES))
    query = command.add_parser("query", help="Run a read-only query on a verified slice.")
    query.add_argument("slice_dir")
    query.add_argument("--sql", required=True)
    query.add_argument("--max-rows", type=int, default=50)
    add_precision_arguments(query)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            result = create_review_slice(args.source, args.destination,
                                         start_s=args.start_s, end_s=args.end_s,
                                         object_ids=args.object,
                                         families=args.family or ("state", "relative", "control", "events"))
        else:
            selected = query_review_slice(args.slice_dir, args.sql, max_rows=args.max_rows)
            rows, precision = format_query_rows(
                selected, decimal_places=args.decimal_places,
                column_decimal_places=parse_column_places(args.column_decimal_places),
            )
            result = {"columns": selected.columns, "rows": rows, **precision,
                      "row_count": selected.row_count, "truncated": selected.truncated}
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"review slice failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

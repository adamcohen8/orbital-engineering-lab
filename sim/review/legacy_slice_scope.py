"""Recover participant identities on a slice copy of a pre-0.16 review store."""

import hashlib
import json
import sqlite3
from functools import lru_cache

from sim.analysis.access_chains import Link, parse_chain
from sim.security.input_reads import DEFAULT_MAX_READ_BYTES


def _bind_docking(db, columns, config, objects):
    docking = config.get("simulator", {}).get("docking")
    if not isinstance(docking, dict) or docking.get("enabled") is not True:
        return
    probe, receiver = (docking[role]["object_id"] for role in ("probe", "receiver"))
    if probe not in objects or receiver not in objects or probe == receiver:
        return
    if {"source", "event_type", "object_id"} <= columns.get("events", set()):
        conflict = db.execute(
            "SELECT 1 FROM events WHERE source = 'docking_dynamics' AND event_type GLOB 'docking_*' "
            "AND object_id IS NOT ? LIMIT 1", (f"{probe},{receiver}",),
        ).fetchone()
        if conflict:
            return
    for name in ("probe_id", "receiver_id"):
        db.execute(f"ALTER TABLE docking_samples ADD COLUMN {name} TEXT")
        columns["docking_samples"].add(name)
    db.execute("UPDATE docking_samples SET probe_id=?, receiver_id=?", (probe, receiver))


def _bind_chains(db, columns, config, objects):
    orbital = config.get("outputs", {}).get("orbital_analysis")
    if not isinstance(orbital, dict) or orbital.get("enabled") is not True:
        return
    links = orbital["directed_links"]
    catalog = {row["analysis_id"]: Link.from_scenario(row) for row in links}
    coverage = {row["analysis_id"]: (row["source_object_id"], row["order"]) for row in orbital.get("coverage", [])}
    definitions = orbital["access_chains"]
    if len(catalog) != len(links) or len({row["analysis_id"] for row in definitions}) != len(definitions):
        return
    conflicts = set()
    endpoint_fields = ("tx_endpoint_kind", "tx_object_id", "rx_endpoint_kind", "rx_object_id")
    if {"analysis_id", *endpoint_fields} <= columns.get("link_summary", set()):
        for key, *recorded in db.execute(f"SELECT analysis_id, {', '.join(endpoint_fields)} FROM link_summary"):
            link = catalog.get(key)
            if link and any(
                saved is not None and saved != expected
                for saved, expected in zip(recorded, (*link.source, *link.destination), strict=True)
            ):
                conflicts.add(key)
    counts = dict(db.execute(
        "SELECT analysis_id, MAX(path_count) FROM access_chain_summary GROUP BY analysis_id HAVING COUNT(*)=1"
    ))
    for raw in definitions:
        chain = parse_chain(raw, catalog, coverage)
        if counts.get(chain.analysis_id) != len(chain.paths) or any(conflicts.intersection(path.links) for path in chain.paths):
            continue
        paths = {}
        for path in chain.paths:
            endpoints = [catalog[path.links[0]].source, *(catalog[key].destination for key in path.links)]
            paths[path.path_id] = {name for kind, name in endpoints if kind == "spacecraft"}
        participants = set().union(*paths.values())
        if not participants or not participants <= objects:
            continue
        _write_chain_scope(db, columns, chain.analysis_id, paths, participants, catalog[chain.paths[0].links[0]].source)


def _write_chain_scope(db, columns, chain_id, paths, participants, source):
    def encode(ids):
        return json.dumps(sorted(ids), separators=(",", ":"))

    @lru_cache(maxsize=256)
    def segment_scope(raw, count):
        try:
            ids = json.loads(raw)
            if not isinstance(ids, list) or len(ids) != count or len(set(ids)) != count:
                return None
            return encode(set().union(*(paths[key] for key in ids))) if ids else encode(participants)
        except (ValueError, KeyError, TypeError, RecursionError):
            return None

    db.create_function("legacy_segment_scope", 2, segment_scope)
    db.create_function("legacy_path_scope", 1, {key: encode(ids) for key, ids in paths.items()}.get)
    for table, required, expression in (
        ("access_chain_windows", {"path_id"}, "legacy_path_scope(path_id)"),
        ("access_chain_ranked_samples", {"path_id"}, "legacy_path_scope(path_id)"),
        ("access_chain_segments", {"path_ids_json", "path_count"}, "legacy_segment_scope(path_ids_json, path_count)"),
    ):
        fields = columns.get(table)
        if fields is None:
            continue
        if not (required | {"analysis_id"}) <= fields:
            return
        if "participant_object_ids_json" not in fields:
            db.execute(f"ALTER TABLE {table} ADD COLUMN participant_object_ids_json TEXT")
            fields.add("participant_object_ids_json")
        db.execute(f"UPDATE {table} SET participant_object_ids_json={expression} WHERE analysis_id=?", (chain_id,))
        if db.execute(f"SELECT 1 FROM {table} WHERE analysis_id=? AND participant_object_ids_json IS NULL LIMIT 1",
                      (chain_id,)).fetchone():
            # A stored path contradicts this definition. Without a parent binding
            # the normal slice predicate also excludes all the chain's children.
            return
    if "participant_object_ids_json" not in columns["access_chain_summary"]:
        db.execute("ALTER TABLE access_chain_summary ADD COLUMN participant_object_ids_json TEXT")
        columns["access_chain_summary"].add("participant_object_ids_json")
    db.execute("UPDATE access_chain_summary SET participant_object_ids_json=? WHERE analysis_id=?",
               (encode(participants), chain_id))
    if "source_object_id" not in columns["access_chain_summary"]:
        db.execute("ALTER TABLE access_chain_summary ADD COLUMN source_object_id TEXT")
        columns["access_chain_summary"].add("source_object_id")
    if source[0] == "spacecraft":
        db.execute("UPDATE access_chain_summary SET source_object_id=? WHERE analysis_id=?", (source[1], chain_id))


def recover_slice_participants(db: sqlite3.Connection, columns: dict[str, set[str]], families, objects) -> None:
    """Enrich legacy tables only from normalized JSON whose stored digest matches."""
    docking = (
        "relative" in families and "docking_samples" in columns
        and {"probe_id", "receiver_id"}.isdisjoint(columns["docking_samples"])
    )
    access = (
        "access" in families and {"analysis_id", "path_count"} <= columns.get("access_chain_summary", set())
        and all("participant_object_ids_json" not in fields for name, fields in columns.items()
                if name.startswith("access_chain_"))
    )
    if not (access or docking) or not {"config_sha256", "config_json"} <= columns["run_metadata"]:
        return
    # Bound the payload before SQLite returns it to Python. No external path or plugin is consulted.
    record = db.execute(
        "SELECT CAST(config_json AS BLOB), config_sha256 FROM run_metadata "
        "WHERE typeof(config_json)='text' AND length(CAST(config_json AS BLOB)) <= ?", (DEFAULT_MAX_READ_BYTES,),
    ).fetchone()
    if not record or hashlib.sha256(record[0]).hexdigest() != record[1]:
        return
    try:
        config = json.loads(record[0])
    except (ValueError, RecursionError):
        return
    for needed, bind in ((docking, _bind_docking), (access, _bind_chains)):
        if needed:
            try:
                bind(db, columns, config, objects)
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
                # Incomplete historical evidence leaves the corresponding rows unbound.
                continue

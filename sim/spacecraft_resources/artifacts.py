"""Resource truth evidence writers; no sensor or estimator semantics implied."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from operator import itemgetter
from pathlib import Path

from sim.spacecraft_resources.model import ENERGY_RATES
from sim.spacecraft_resources.network import NODE_FIELDS, NODE_PREFIX

COLUMNS = (
    "time_s",
    "interval_start_s",
    "sunlit_fraction",
    "solar_irradiance_w_m2",
    "temperature_k",
    "solar_heat_w",
    "albedo_heat_w",
    "earth_ir_heat_w",
    "internal_heat_w",
    "radiated_heat_w",
    "stored_heat_w",
    "thermal_balance_residual_w",
    "atmospheric_heat_rate_w_m2",
    "atmospheric_heat_w",
    "atmospheric_heat_energy_j",
    "atmospheric_heat_load_j_m2",
    "atmospheric_heat_capture_fraction",
    "atmospheric_heat_regime",
    "solar_generation_w",
    "load_demand_w",
    "load_served_w",
    "unmet_load_w",
    "curtailed_power_w",
    "battery_charge_w",
    "battery_discharge_w",
    "battery_energy_wh",
    "battery_soc",
    "battery_loss_w",
    "conversion_loss_w",
    "electrical_heat_w",
    "power_balance_residual_w",
) + tuple(key + "_energy_j" for key in ENERGY_RATES)
_SAMPLE_TIME = itemgetter("time_s")

# Resource histories started as a mapping of object ID to scalar time rows.
# Keep that contract intact while allowing newer owners to retain sparse event
# and activity records alongside those rows.  These fields are deliberately
# additive and are removed from the scalar row before CSV/SQLite insertion.
_RECORD_FIELDS = (
    "events", "resource_events", "loads", "resource_loads", "limits",
    "resource_limits", "activities", "resource_activities", "link_flows",
    "resource_link_flows",
)
_RECORD_ALIASES = {
    "events": "resource_events", "resource_events": "resource_events",
    "loads": "resource_loads", "resource_loads": "resource_loads",
    "limits": "resource_limits", "resource_limits": "resource_limits",
    "activities": "resource_activities", "resource_activities": "resource_activities",
    "link_flows": "resource_link_flows", "resource_link_flows": "resource_link_flows",
}

# Stable columns make the records useful to review clients without requiring
# them to parse a JSON blob.  ``detail_json`` is retained for owner-specific
# metadata that does not yet have a common field.
_RECORD_COLUMNS = {
    "resource_events": (
        "object_id", "time_s", "event_id", "kind", "phase", "status",
        "reason", "component_id", "activity_id", "load_id", "value", "units", "detail_json",
    ),
    "resource_loads": (
        "object_id", "time_s", "activity_id", "load_id", "component_id", "kind",
        "interval_start_s",
        "requested_w", "enabled_w", "served_w", "unmet_w", "withheld_w", "heat_w", "priority",
        "requested_energy_j", "enabled_energy_j", "served_energy_j", "unmet_energy_j", "withheld_energy_j",
        "status", "reason", "detail_json",
    ),
    "resource_limits": (
        "object_id", "time_s", "limit_id", "component_id", "metric", "value", "lower", "upper",
        "margin", "units", "status", "reason", "detail_json",
    ),
    "resource_activities": (
        "object_id", "time_s", "activity_id", "kind", "status", "reason",
        "planned_start_s", "planned_end_s", "actual_start_s", "actual_end_s",
        "requested_energy_j", "served_energy_j", "data_bytes", "detail_json",
    ),
    "resource_link_flows": (
        "object_id", "time_s", "interval_start_s", "source_node_id", "target_node_id", "link_id", "direction",
        "heat_w", "heat_energy_j", "conductive_heat_w", "units", "detail_json",
    ),
}


def _finite_time(value, fallback=0.0):
    try:
        result = float(fallback if value is None else value)
    except (TypeError, ValueError):
        return float(fallback)
    return result if math.isfinite(result) else float(fallback)


def _record_payload(value):
    """Normalize one record field to a sequence of mapping records."""

    if value is None:
        return ()
    if isinstance(value, Mapping):
        # A mapping with a record-shaped key is one record.  A mapping whose
        # values are records is also accepted for convenient owner grouping.
        record_keys = {"time_s", "event_id", "activity_id", "component_id", "limit_id", "load_id", "source_node_id", "target_node_id"}
        if record_keys.intersection(value):
            return (dict(value),)
        values = list(value.values())
        if all(isinstance(item, Mapping) for item in values):
            return tuple(dict(item) for item in values)
        return (dict(value),)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(dict(item) for item in value if isinstance(item, Mapping))
    return ()


def _looks_like_record_collection(value):
    """Distinguish a top-level sparse collection from a legacy object ID."""

    record_keys = {
        "event_id", "activity_id", "component_id", "limit_id", "load_id",
        "source_node_id", "target_node_id", "link_id",
    }
    if isinstance(value, Mapping):
        if record_keys.intersection(value):
            return True
        return any(_looks_like_record_collection(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(
            isinstance(item, Mapping) and bool(record_keys.intersection(item))
            for item in value
        )
    return False


def _records_from_histories(histories):
    """Return scalar object histories and normalized sparse resource records.

    The legacy input is ``{object_id: [row, ...]}``.  A resource owner may
    additionally provide ``objects`` plus top-level record collections, or
    attach record collections to individual rows.  This adapter intentionally
    accepts both forms so old payload readers remain unchanged.
    """

    if not isinstance(histories, Mapping):
        return {}, {name: [] for name in _RECORD_COLUMNS}
    # Both persisted JSON artifacts nest their sparse tables under
    # "records"; runtime callers may supply those same tables alongside
    # "objects". Legacy object IDs can also be named "objects".
    nested = histories.get("records")
    if isinstance(nested, Mapping) and any(field in nested for field in _RECORD_FIELDS):
        histories = {**nested, **histories}
    wrapper = isinstance(histories.get("objects"), Mapping) or any(
        field in histories and _looks_like_record_collection(histories[field])
        for field in _RECORD_FIELDS
    )
    objects = histories.get("objects", {}) if wrapper else histories
    objects = objects if isinstance(objects, Mapping) else {}
    normalized = {str(oid): [] for oid in objects}
    records = {name: [] for name in _RECORD_COLUMNS}
    detached = {name: [] for name in _RECORD_COLUMNS}
    if wrapper:
        for field in _RECORD_FIELDS:
            name = _RECORD_ALIASES[field]
            payload = histories.get(field)
            if isinstance(payload, Mapping) and not {"time_s", "event_id", "activity_id", "component_id", "limit_id", "load_id", "source_node_id", "target_node_id"}.intersection(payload):
                for oid, value in payload.items():
                    for item in _record_payload(value):
                        if not item.get("object_id"):
                            item["object_id"] = str(oid)
                        detached[name].append(item)
            else:
                for item in _record_payload(payload):
                    item.setdefault("object_id", "")
                    detached[name].append(item)
    # A detached table for one vehicle must not suppress legacy fields
    # on a different vehicle sharing the same run. An explicitly empty
    # table still suppresses derivation for all vehicles.
    declared = {
        _RECORD_ALIASES[field] for field in _RECORD_FIELDS
        if wrapper and histories.get(field) is not None
    }
    owners = {name: {str(row.get("object_id", "")) for row in detached[name]} for name in declared}
    # Plain thermal histories cannot contribute nested records or legacy
    # controls. Recheck their keys each call, then keep the same detached
    # row copies without parsing every node field for three sparse tables.
    scalar_only = _scalar_only_histories(objects)
    for oid, raw_rows in objects.items():
        if scalar_only:
            normalized[oid] = [row.copy() for row in raw_rows]
            continue
        rows = raw_rows if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes, bytearray)) else ()
        explicit_categories = set()
        for raw in rows:
            if not isinstance(raw, Mapping):
                continue
            row = dict(raw)
            row_time = _finite_time(row.get("time_s"))
            for field in _RECORD_FIELDS:
                payload = row.pop(field, None)
                name = _RECORD_ALIASES[field]
                if payload is not None:
                    explicit_categories.add(name)
                for item in _record_payload(payload):
                    if not item.get("object_id"):
                        item["object_id"] = str(oid)
                    item.setdefault("time_s", row_time)
                    records[name].append(item)
            normalized[str(oid)].append(row)
        _derive_resource_records(
            str(oid), normalized[str(oid)], records,
            skip_categories=explicit_categories | {
                name for name, ids in owners.items() if not ids or "" in ids or str(oid) in ids
            },
        )
    for name, table in detached.items():
        records[name].extend(table)
    for _name, rows in records.items():
        rows.sort(key=lambda row: (str(row.get("object_id", "")), _finite_time(row.get("time_s"))))
        # A state row may carry a cumulative event ledger while the same
        # event is also attached as a sparse endpoint record.  Retain one
        # canonical copy without collapsing distinct loads/flows accepted at
        # the same output time.
        seen = set()
        unique = []
        for row in rows:
            if _name == "resource_events":
                key = (str(row.get("object_id", "")), row.get("event_id"), _finite_time(row.get("time_s")))
            elif _name == "resource_loads":
                key = (
                    str(row.get("object_id", "")), _finite_time(row.get("time_s")),
                    row.get("interval_start_s"), row.get("load_id"),
                )
            elif _name == "resource_link_flows":
                key = (
                    str(row.get("object_id", "")), _finite_time(row.get("time_s")),
                    row.get("interval_start_s"), row.get("link_id"), row.get("heat_w"),
                    row.get("source_node_id"), row.get("target_node_id"),
                )
            else:
                key = None
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            unique.append(row)
        records[_name] = unique
    return normalized, records


def _derive_resource_records(object_id, rows, records, *, skip_categories=()):
    """Derive review-friendly records from the compact control state keys.

    The resource owner stores control state in scalar rows so checkpoints and
    legacy consumers remain cheap.  This pass expands those keys into the
    sparse/event tables without changing the source history.
    """

    previous_codes = {}
    for row in rows:
        time_s = _finite_time(row.get("time_s"))
        prefixes = sorted({
            key.split(".")[1]
            for key in row
            if key.startswith("resource_load.") and key.count(".") >= 2
        })
        for identifier in prefixes if "resource_loads" not in skip_categories else ():
            prefix = f"resource_load.{identifier}."
            requested = row.get(prefix + "nominal_load_w")
            if requested is None:
                requested = row.get(prefix + "load_demand_w")
            if requested is None:
                continue
            records["resource_loads"].append({
                "object_id": object_id,
                "time_s": time_s,
                "load_id": identifier,
                "interval_start_s": row.get("interval_start_s"),
                "requested_w": requested,
                "enabled_w": row.get(prefix + "load_demand_w"),
                "served_w": row.get(prefix + "load_served_w"),
                "unmet_w": row.get(prefix + "unmet_load_w"),
                "withheld_w": row.get(prefix + "withheld_load_w"),
                "heat_w": row.get(prefix + "heat_w"),
                "requested_energy_j": row.get(prefix + "requested_energy_j"),
                "enabled_energy_j": row.get(prefix + "enabled_energy_j"),
                "served_energy_j": row.get(prefix + "served_energy_j"),
                "unmet_energy_j": row.get(prefix + "unmet_energy_j"),
                "withheld_energy_j": row.get(prefix + "withheld_energy_j"),
                "status": (
                    "unmet" if float(row.get(prefix + "unmet_load_w", 0.0) or 0.0) > 1e-12
                    else "withheld" if float(row.get(prefix + "withheld_load_w", 0.0) or 0.0) > 1e-12
                    else "served"
                ),
            })
        controls = sorted({
            key.split(".")[1]
            for key in row
            if key.startswith("resource_control.") and key.count(".") >= 2
            and key.split(".")[1] not in {"heater"}
        })
        for identifier in controls if "resource_events" not in skip_categories else ():
            prefix = f"resource_control.{identifier}."
            code = int(round(float(row.get(prefix + "last_event_code", 0.0) or 0.0)))
            if code and code != previous_codes.get(identifier, 0):
                event_time = _finite_time(row.get(prefix + "last_event_time_s"), time_s)
                records["resource_events"].append({
                    "object_id": object_id,
                    "time_s": event_time,
                    "event_id": f"{identifier}-{'trip' if code == 1 else 'restart'}-{event_time:g}",
                    "kind": "thermal_limit" if code == 1 else "thermal_restart",
                    "status": "suspended" if code == 1 and float(row.get(prefix + "active_fraction", 1.0)) == 0.0 else "throttled" if code == 1 else "restarted",
                    "component_id": identifier,
                    "value": row.get(prefix + "peak_temperature_k"),
                    "units": "K",
                })
            previous_codes[identifier] = code
        # Network owners may expose per-link fields without requiring a new
        # scalar schema.  Recognize both ``thermal_link`` and ``resource_link``
        # prefixes and retain the signed transfer as supplied.
        if "resource_link_flows" in skip_categories:
            continue
        link_rows = {}
        for key, value in row.items():
            parts = key.split(".")
            if len(parts) != 3 or parts[0] not in {"thermal_link", "resource_link"}:
                continue
            link_row = link_rows.setdefault(
                parts[1],
                {
                    "object_id": object_id,
                    "time_s": time_s,
                    "interval_start_s": row.get("interval_start_s"),
                    "link_id": parts[1],
                },
            )
            link_row[parts[2]] = value
        records["resource_link_flows"].extend(link_rows.values())


def normalize_resource_histories(histories):
    """Public adapter returning ``(object histories, sparse records)``."""

    return _records_from_histories(histories)


def _record_value(row, field):
    value = row.get(field)
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return value


def _review_record_rows(rows, columns):
    for index, row in enumerate(rows):
        # Native link records contain only scalar strings and floats. Keep
        # nested metadata and unusual types on the existing JSON path.
        if type(row) is dict and all(
            type(value) is float or type(value) is str or value is None
            for value in row.values()
        ):
            yield (index, *map(row.get, columns))
        else:
            yield (index, *(_record_value(row, field) for field in columns))


def _write_record_table(conn, table, rows):
    columns = _RECORD_COLUMNS[table]
    conn.execute(
        f'CREATE TABLE "{table}" ('
        + '"record_index" INTEGER NOT NULL, '
        + ", ".join(f'"{field}" REAL' if field in {"time_s", "interval_start_s", "value", "lower", "upper", "margin", "requested_w", "enabled_w", "served_w", "unmet_w", "withheld_w", "heat_w", "priority", "planned_start_s", "planned_end_s", "actual_start_s", "actual_end_s", "requested_energy_j", "enabled_energy_j", "served_energy_j", "unmet_energy_j", "withheld_energy_j", "data_bytes", "heat_energy_j", "conductive_heat_w"} else f'"{field}" TEXT' for field in columns)
        + ', PRIMARY KEY(object_id, time_s, record_index))'
    )
    if rows:
        conn.executemany(
            f'INSERT INTO "{table}" (record_index, ' + ",".join(f'"{field}"' for field in columns) + ") VALUES (" + ",".join("?" for _ in range(len(columns) + 1)) + ")",
            _review_record_rows(rows, columns),
        )


def _columns(histories):
    columns = list(COLUMNS)
    for marker, extra in (
        ("housekeeping_served_energy_j", ("housekeeping_served_w", "housekeeping_served_energy_j")),
        ("applied_heat_energy_j", ("applied_heat_w", "applied_heat_energy_j")),
    ):
        if any(any(marker in row for row in rows) for rows in histories.values()):
            columns.extend(extra)
    known = set(columns)
    known.update(key + "_energy_j" for key in ENERGY_RATES)
    extras = set()
    for rows in histories.values():
        for row in rows:
            for key, value in row.items():
                if (
                    key in known
                    or key.startswith(NODE_PREFIX)
                    or key.startswith("thermal_face.")
                    or key.startswith("thermal_link.")
                    or key.startswith("resource_link.")
                ):
                    continue
                if key in _RECORD_FIELDS or isinstance(value, (Mapping, list, tuple)):
                    continue
                extras.add(str(key))
    columns.extend(sorted(extras - set(columns)))
    return columns


def _node_fields(histories):
    if any(any(key.endswith(".peak_temperature_k") for row in rows for key in row) for rows in histories.values()):
        return (*NODE_FIELDS, "applied_heat_w", "stored_heat_w", "peak_temperature_k", "peak_time_s")
    return NODE_FIELDS


FACE_FIELDS = (
    "area_m2",
    "applied_flux_w_m2",
    "applied_heat_w",
    "applied_heat_energy_j",
    "atmospheric_heat_w",
    "atmospheric_heat_energy_j",
    "atmospheric_heat_load_j_m2",
)


def _face_ids(rows):
    identities = set()
    for row in rows:
        for key in row:
            if not key.startswith("thermal_face."):
                continue
            parts = key.split(".")
            if len(parts) != 3 or not parts[1] or parts[2] not in FACE_FIELDS:
                continue
            # An atmospheric-heating face need not be a scheduled face.  Its
            # ledger keys can therefore first appear after the initial row.
            identities.add(parts[1])
    return sorted(identities)


def _node_ids(rows):
    # Node identities usually appear at initialization, but sparse histories
    # may begin before a resource owner emits its first node record.
    identities = {
        key.split(".")[1]
        for row in rows
        for key in row
        if key.startswith(NODE_PREFIX) and key.endswith(".temperature_k")
    }
    return tuple(sorted(identities))


def _flat_record_tables(records, *, for_batch):
    # Normalization owns each row dict but only shallow-copies its values.
    # Keep the original encodings for nested/custom details, empty rows and
    # nonfinite values (including the indented encoder's error messages).
    for rows in records.values():
        for row in rows:
            if for_batch and not row:
                return False
            for key, value in row.items():
                if type(key) is not str:
                    return False
                if type(value) is float:
                    if for_batch and not math.isfinite(value):
                        return False
                elif type(value) is int:
                    # 2048 bits need at most 617 decimal digits, below even
                    # Python's minimum configurable conversion limit (640).
                    if for_batch and value.bit_length() > 2048:
                        return False
                elif type(value) is not str and type(value) is not bool and value is not None:
                    return False
    return True


def _encoded_flat_table(rows):
    if not rows:
        return "[]"
    # With indent omitted, Python 3.10-3.12 can use the C encoder. Each
    # row is a nonempty flat dict. A literal newline cannot occur in a
    # JSON string, so only record boundaries match between [{ and }].
    separator = ",\n        "
    raw = json.dumps(rows, separators=(separator, ": "), allow_nan=False)
    body = raw[2:-2].replace("}" + separator + "{", "\n      },\n      {\n        ")
    return "[\n      {\n        " + body + "\n      }\n    ]"


def _encoded_resource_json(payload):
    """Return the combined JSON and any reusable top-level records member."""
    records = payload.get("records")
    if records and _flat_record_tables(records, for_batch=True):
        # Only detached, built-in scalars are attempted here. Leave objects
        # (which may contain custom mappings) untouched until this succeeds.
        try:
            tables = ",\n".join(
                "    " + json.dumps(name) + ": " + _encoded_flat_table(rows)
                for name, rows in records.items()
            )
        except (TypeError, ValueError, OverflowError, RecursionError):
            # Fall through outside the handler. The full encoder determines
            # error order and attaches the original path notes and context.
            pass
        else:
            prefix = json.dumps({**payload, "records": {}}, indent=2, allow_nan=False).removesuffix(
                '\n  "records": {}\n}'
            )
            suffix = '\n  "records": {\n' + tables + "\n  }\n}\n"
            return prefix + suffix, suffix
    return json.dumps(payload, indent=2, allow_nan=False) + "\n", None


def _csv_layout_histories(objects):
    """Use the union of plain telemetry keys for column discovery."""
    if not _scalar_only_histories(objects):
        return objects
    merged = {}
    for rows in objects.values():
        for row in rows:
            merged.update(row)
    # Every standard scalar, node or face column is selected by key only.
    # An extra column depends on its value type in *any* row, so keep the
    # full history when extras or nonstandard fields could be present.
    known = set(COLUMNS)
    if any(key not in known and not key.startswith((NODE_PREFIX, "thermal_face.")) for key in merged):
        return objects
    return {"": (merged,)}


def write_resource_artifacts(outdir, histories):
    root = Path(outdir)
    objects, records = _records_from_histories(histories)
    json_path = root / "spacecraft_resources.json"
    payload = {"schema_version": 1, "semantics": "simulation_truth", "objects": objects}
    if any(records.values()):
        payload["schema_version"] = 2
        payload["records"] = records
    combined, suffix = _encoded_resource_json(payload)
    json_path.write_text(combined)
    if suffix is None and "records" in payload and _flat_record_tables(records, for_batch=False):
        # Successful full encodings of immutable rows can still share the
        # original top-level member, including large but valid integers.
        start = combined.find('\n  "records": ')
        if start >= 0:
            suffix = combined[start:]
    del combined
    csv_path = root / "spacecraft_resources.csv"
    with csv_path.open("w", newline="") as stream:
        layout = _csv_layout_histories(objects)
        node_ids = sorted({node for rows in layout.values() for node in _node_ids(rows)})
        fields = _node_fields(layout)
        node_columns = [f"{NODE_PREFIX}{node}.{field}" for node in node_ids for field in fields]
        faces = sorted({face for rows in layout.values() for face in _face_ids(rows)})
        face_columns = [f"thermal_face.{face}.{field}" for face in faces for field in FACE_FIELDS]
        writer = csv.DictWriter(stream, fieldnames=("object_id", *_columns(layout), *node_columns, *face_columns))
        writer.writeheader()
        for oid, rows in objects.items():
            if layout is not objects:
                # Plain layouts have no raw link keys. Keep DictWriter's
                # original strict field checks and scalar formatting.
                writer.writerows({"object_id": oid, **row} for row in rows)
                continue
            # Raw link fields are indexed by the separate link-flow ledger.
            # Keep the scalar CSV strict so unrelated new fields cannot vanish.
            writer.writerows(
                {"object_id": oid, **{k: v for k, v in row.items() if not k.startswith(("thermal_link.", "resource_link."))}}
                for row in rows
            )
    result = {"spacecraft_resources_json": str(json_path), "spacecraft_resources_csv": str(csv_path)}
    if any(records.values()):
        records_path = root / "spacecraft_resource_records.json"
        header = {"schema_version": 1, "semantics": "simulation_truth"}
        if suffix is None:
            standalone = json.dumps({**header, "records": records}, indent=2, allow_nan=False) + "\n"
        else:
            prefix = json.dumps(header, indent=2, allow_nan=False).removesuffix("\n}")
            standalone = prefix + "," + suffix
        records_path.write_text(standalone)
        result["spacecraft_resource_records_json"] = str(records_path)
    return result


def _thermal_key_rows(rows):
    # Node and face discovery only needs the union of field names. Include
    # fields appearing after initialization and preserve custom key behavior.
    if len(rows) < 2:
        return rows
    keys = set()
    for row in rows:
        if not all(type(key) is str for key in row):
            return rows
        keys.update(row)
    return (keys,)


def _thermal_review_rows(objects, layouts, names, prefix, fields):
    for oid, rows in objects.items():
        # Only preformat the exact-string layouts built by _thermal_key_rows.
        # A custom key can return an identifier with a user-defined __format__.
        # Look up time_s first, then format each name as its row is consumed.
        if layouts[oid] is rows:
            for row in rows:
                for name in names[oid]:
                    yield (oid, row["time_s"], name, *(row.get(f"{prefix}{name}.{field}") for field in fields))
            continue
        # Construct each lookup string once per object. Missing values in
        # earlier samples still bind as NULL in the complete rectangular table.
        lookups = [
            (name, tuple(f"{prefix}{name}.{field}" for field in fields))
            for name in names[oid]
        ]
        for row in rows:
            for name, keys in lookups:
                yield (oid, row["time_s"], name, *map(row.get, keys))


def insert_resource_review(conn, histories):
    objects, records = _records_from_histories(histories)
    if not objects and not any(records.values()):
        return
    if objects:
        columns = _columns(objects)
        conn.execute(
            "CREATE TABLE spacecraft_resources (object_id TEXT NOT NULL, "
            + ", ".join(f'"{key}" REAL' for key in columns)
            + ", PRIMARY KEY(object_id, time_s))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_resources VALUES (" + ",".join("?" for _ in range(len(columns) + 1)) + ")",
            ((oid, *map(row.get, columns)) for oid, rows in objects.items() for row in rows),
        )

    layouts = {oid: _thermal_key_rows(rows) for oid, rows in objects.items()}
    for table, key, prefix, fields, identities in (
        ("spacecraft_thermal_nodes", "node_id", NODE_PREFIX, _node_fields(layouts), _node_ids),
        ("spacecraft_thermal_faces", "face_id", "thermal_face.", FACE_FIELDS, _face_ids),
    ):
        names = {oid: identities(rows) for oid, rows in layouts.items()}
        if not any(names.values()):
            continue
        conn.execute(
            f"CREATE TABLE {table} (object_id TEXT NOT NULL, time_s REAL NOT NULL, "
            f"{key} TEXT NOT NULL, " + ", ".join(f"{field} REAL" for field in fields)
            + f", PRIMARY KEY(object_id, time_s, {key}))"
        )
        conn.executemany(
            f"INSERT INTO {table} VALUES (" + ",".join("?" for _ in range(3 + len(fields))) + ")",
            _thermal_review_rows(objects, layouts, names, prefix, fields),
        )
    if any(records.values()):
        # Keep the additive family discoverable as one contract.  Empty
        # members are intentionally present on new sparse-record stores so a
        # saved query can return zero rows instead of failing on a missing
        # optional table.  Legacy flat histories take the branch above only.
        for table, rows in records.items():
            _write_record_table(conn, table, rows)


def resource_snapshot(histories, time_s):
    # Scalar snapshots need only the nearest row of each sorted history.
    # Normalizing every interval and rebuilding the sparse tables at every
    # snapshot would make incremental simulation history reads quadratic.
    if not isinstance(histories, Mapping):
        return {}
    if isinstance(histories.get("objects"), Mapping):
        histories = histories["objects"]
    elif any(field in histories and _looks_like_record_collection(histories[field]) for field in _RECORD_FIELDS):
        return {}
    result = {}
    for oid, rows in histories.items():
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
            continue
        index = bisect_left(rows, time_s, key=_SAMPLE_TIME)
        if index == len(rows) or (
            index > 0 and time_s - _SAMPLE_TIME(rows[index - 1]) <= _SAMPLE_TIME(rows[index]) - time_s
        ):
            index -= 1
        if index >= 0 and abs(_SAMPLE_TIME(rows[index]) - time_s) < 1e-9:
            result[str(oid)] = {key: value for key, value in rows[index].items() if key not in _RECORD_FIELDS}
    return result


def _scalar_only_histories(objects):
    """Check the live payload for any possible sparse record source."""
    if type(objects) is not dict:
        return False
    from operator import is_

    # Keep these prefixes in sync with _derive_resource_records. The
    # retained scalar histories are mutable, so check every row on every
    # call. Identical key objects can reuse the previous layout check.
    prefixes = ("resource_load.", "resource_control.", "thermal_link.", "resource_link.")
    layout = ()
    for oid, rows in objects.items():
        if type(oid) is not str or type(rows) not in (list, tuple):
            return False
        for row in rows:
            if type(row) is not dict:
                return False
            if len(layout) != len(row) or not all(map(is_, layout, row)):
                layout = tuple(row)
                if any(type(key) is not str or key in _RECORD_FIELDS or key.startswith(prefixes) for key in layout):
                    return False
            if type(row.get("time_s")) is not float:
                return False
    return True


def resource_records_snapshot(records, time_s, *, tolerance=1e-9):
    """Return sparse records associated with one exact simulation snapshot.

    Resource events are state transitions, so a snapshot includes records at
    that committed time only.  This avoids implying that a later activity or
    limit crossing was already known at an earlier state.
    """

    if not isinstance(records, Mapping):
        return {}
    target = float(time_s)
    # Completed runs pass a mutable wrapper even with no detached records.
    # Recheck every row for nested records and legacy controls on each call,
    # without copying and expanding an entire scalar history to return {}.
    if (
        type(records) is dict and len(records) == 1 and type(next(iter(records))) is str
        and _scalar_only_histories(records.get("objects"))
    ):
        return {}

    def matching(rows):
        return [
            row for row in rows
            if isinstance(row, Mapping) and abs(_finite_time(row.get("time_s")) - target) <= tolerance
        ]

    # Detached runtime ledgers can contain multiple objects and need not be
    # time ordered. Filter before copying, sorting and deduplicating. Scalar
    # histories still need the adapter because nested events can have a time
    # different from their enclosing output row.
    if all(
        key in _RECORD_COLUMNS and isinstance(rows, (list, tuple))
        and (not rows or _looks_like_record_collection(rows))
        for key, rows in records.items()
    ):
        selected = {key: matching(rows) for key, rows in records.items()}
        _, normalized = _records_from_histories({"objects": {}, **selected})
        return {name: rows for name, rows in normalized.items() if rows}
    _, normalized = _records_from_histories(records)
    return {name: rows for name, items in normalized.items() if (rows := matching(items))}


class ResourceRecordIndex:
    """Track live ledger ordering and when legacy expansion is necessary.

    No row references are retained. Trimming a history prefix keeps the
    ordering guarantee, and can at worst leave a conservative fallback.
    """

    def __init__(self):
        self.unordered = set()
        self._recent = {}
        self.explicit = set()
        self.scalar = set()
        self.nested = False

    def observe_record(self, field, ledger, item):
        if ledger:
            previous = _finite_time(ledger[-1]["time_s"])
            current = _finite_time(item["time_s"])
            if previous > current:
                self.unordered.add(field)
            if field in self.unordered:
                # Subintervals from a second vehicle can precede the first
                # vehicle's endpoint. Track the suffix since the last new
                # maximum. At the first inversion the prefix was ordered.
                peak, earlier, count = self._recent.get(field, (previous, previous, 0))
                if current > peak:
                    peak, earlier, count = current, peak, 0
                self._recent[field] = peak, earlier, count + 1
        elif field in self.unordered:
            self._recent.pop(field, None)
        self.explicit.add((str(item["object_id"]), field))

    def observe_scalars(self, object_id, row):
        for key, value in row.items():
            if key in _RECORD_FIELDS:
                self.nested = True
            elif key.startswith("resource_load.") and key.endswith((".nominal_load_w", ".load_demand_w")):
                self.scalar.add((object_id, "resource_loads"))
            elif key.startswith("resource_control.") and key.endswith(".last_event_code") and value:
                self.scalar.add((object_id, "resource_events"))
            elif key.startswith(("thermal_link.", "resource_link.")):
                self.scalar.add((object_id, "resource_link_flows"))

    def snapshot(self, histories, records, time_s, *, tolerance=1e-9):
        if self.nested or not self.scalar.issubset(self.explicit):
            return resource_records_snapshot({"objects": histories, **records}, time_s, tolerance=tolerance)
        # Exclude distant rows before copying or normalizing. Use the same
        # absolute-difference test at both edges as the unordered path.
        selected = {}
        for name, rows in records.items():
            if name not in self.unordered:
                first = bisect_left(rows, math.nextafter(time_s - tolerance, -math.inf), key=_record_time)
                last = bisect_left(rows, math.nextafter(time_s + tolerance, math.inf), key=_record_time)
                rows = rows[first:last]
            elif name in self._recent and type(time_s) is float and type(tolerance) is float:
                # Everything before this suffix is at or below earlier.
                # Retention may delete rows, so count can only overestimate
                # the remaining suffix. Older queries still scan all rows.
                _, earlier, count = self._recent[name]
                if time_s > earlier and abs(earlier - time_s) > tolerance:
                    rows = rows[-count:]
            hits = [row for row in rows if abs(_record_time(row) - time_s) <= tolerance]
            if hits:
                selected[name] = hits
        if not selected:
            return {}
        _, normalized = _records_from_histories({"objects": {}, **selected})
        return {name: rows for name, rows in normalized.items() if rows}


def _record_time(row):
    return _finite_time(row.get("time_s"))

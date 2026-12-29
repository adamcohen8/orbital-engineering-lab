"""Versioned scientific evidence over recorded OEL samples."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sim.review.od import _unique
from sim.review.workspace import (
    ReviewQueryError,
    ReviewStoreNotFoundError,
    ReviewWorkspace,
    _effective_legacy_schema,
    _recognized_legacy_oel_schema,
)
from sim.security.input_reads import SecureReadChanged

CONTRACT = "oel.review.scientific.v1"


@dataclass(frozen=True)
class Quantity:
    table: str
    column: str
    units: str
    definition: str
    frame_dependent: bool = True
    # Planetary native coordinates are meaningful only with the recorded
    # primary, NAIF origin, axes and numeric representation.  Keeping this
    # separate from ``frame_dependent`` lets Earth paths retain their older
    # frame/frame-model contract while native body-centred evidence gets the
    # stronger origin guard below.
    origin_dependent: bool = False
    # Resource ledgers are keyed by an object plus a stable component identity
    # (for example ``node_id`` or ``face_id``). Keep that identity in the
    # quantity contract so consumers do not infer it from SQL schema.
    identity_column: str | None = None
    identity_kind: str | None = None


QUANTITIES = {
    quantity_id: quantity
    for quantity_id, quantity in (
        *(
            (f"pos_{axis}_eci_km", Quantity(
                "object_state", f"pos_{axis}_eci_km", "km", f"Cartesian position {axis.upper()} component"
            ))
            for axis in "xyz"
        ),
        *(
            (f"vel_{axis}_eci_km_s", Quantity(
                "object_state", f"vel_{axis}_eci_km_s", "km/s", f"Cartesian velocity {axis.upper()} component"
            ))
            for axis in "xyz"
        ),
        ("radius_km", Quantity("object_orbital_elements", "radius_km", "km", "Recorded position magnitude", False)),
        ("speed_km_s", Quantity("object_orbital_elements", "speed_km_s", "km/s", "Recorded velocity magnitude", False)),
        ("resource_temperature_k", Quantity(
            "spacecraft_resources", "temperature_k", "K", "Recorded spacecraft resource temperature", False
        )),
        ("resource_battery_soc", Quantity(
            "spacecraft_resources", "battery_soc", "1", "Recorded battery state of charge", False
        )),
        ("resource_battery_energy_wh", Quantity(
            "spacecraft_resources", "battery_energy_wh", "Wh", "Recorded battery energy", False
        )),
        ("resource_load_demand_w", Quantity(
            "spacecraft_resources", "load_demand_w", "W", "Recorded spacecraft load demand", False
        )),
        ("resource_load_served_w", Quantity(
            "spacecraft_resources", "load_served_w", "W", "Recorded spacecraft load served", False
        )),
        ("resource_unmet_load_w", Quantity(
            "spacecraft_resources", "unmet_load_w", "W", "Recorded unmet spacecraft load", False
        )),
        ("resource_atmospheric_heat_rate_w_m2", Quantity(
            "spacecraft_resources", "atmospheric_heat_rate_w_m2", "W/m^2",
            "Recorded trajectory atmospheric heat flux supplied to spacecraft resources", False
        )),
        ("resource_atmospheric_heat_w", Quantity(
            "spacecraft_resources", "atmospheric_heat_w", "W",
            "Recorded absorbed trajectory atmospheric heating power", False
        )),
        ("resource_atmospheric_heat_energy_j", Quantity(
            "spacecraft_resources", "atmospheric_heat_energy_j", "J",
            "Recorded cumulative absorbed trajectory atmospheric heating energy", False
        )),
        ("resource_atmospheric_heat_load_j_m2", Quantity(
            "spacecraft_resources", "atmospheric_heat_load_j_m2", "J/m^2",
            "Recorded cumulative trajectory atmospheric heat load per area", False
        )),
        # Thermal component ledgers are emitted by the resource artifact
        # writer. They remain separate from the aggregate spacecraft_resources
        # table so node and face provenance survives review slices and exact
        # sample selection.
        ("thermal_node_temperature_k", Quantity(
            "spacecraft_thermal_nodes", "temperature_k", "K",
            "Recorded thermal-node temperature", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_internal_heat_w", Quantity(
            "spacecraft_thermal_nodes", "internal_heat_w", "W",
            "Recorded thermal-node internal heat", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_absorbed_heat_w", Quantity(
            "spacecraft_thermal_nodes", "absorbed_heat_w", "W",
            "Recorded thermal-node absorbed heat", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_conducted_heat_w", Quantity(
            "spacecraft_thermal_nodes", "conducted_heat_w", "W",
            "Recorded thermal-node conductive heat", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_radiated_heat_w", Quantity(
            "spacecraft_thermal_nodes", "radiated_heat_w", "W",
            "Recorded thermal-node radiated heat", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_stored_heat_w", Quantity(
            "spacecraft_thermal_nodes", "stored_heat_w", "W",
            "Recorded thermal-node stored heat rate", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_applied_heat_w", Quantity(
            "spacecraft_thermal_nodes", "applied_heat_w", "W",
            "Recorded thermal-node applied heat", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_peak_temperature_k", Quantity(
            "spacecraft_thermal_nodes", "peak_temperature_k", "K",
            "Recorded thermal-node peak temperature", False, False, "node_id", "thermal_node",
        )),
        ("thermal_node_peak_time_s", Quantity(
            "spacecraft_thermal_nodes", "peak_time_s", "s",
            "Recorded thermal-node peak-temperature epoch", False, False, "node_id", "thermal_node",
        )),
        ("thermal_face_area_m2", Quantity(
            "spacecraft_thermal_faces", "area_m2", "m^2",
            "Recorded thermal-face area", False, False, "face_id", "thermal_face",
        )),
        ("thermal_face_applied_flux_w_m2", Quantity(
            "spacecraft_thermal_faces", "applied_flux_w_m2", "W/m^2",
            "Recorded thermal-face applied heat flux", False, False, "face_id", "thermal_face",
        )),
        ("thermal_face_applied_heat_w", Quantity(
            "spacecraft_thermal_faces", "applied_heat_w", "W",
            "Recorded thermal-face applied heat", False, False, "face_id", "thermal_face",
        )),
        ("thermal_face_applied_heat_energy_j", Quantity(
            "spacecraft_thermal_faces", "applied_heat_energy_j", "J",
            "Recorded thermal-face applied heat energy", False, False, "face_id", "thermal_face",
        )),
        ("thermal_face_atmospheric_heat_w", Quantity(
            "spacecraft_thermal_faces", "atmospheric_heat_w", "W",
            "Recorded thermal-face atmospheric heating power", False, False, "face_id", "thermal_face",
        )),
        ("thermal_face_atmospheric_heat_energy_j", Quantity(
            "spacecraft_thermal_faces", "atmospheric_heat_energy_j", "J",
            "Recorded cumulative thermal-face atmospheric heating energy", False, False, "face_id", "thermal_face",
        )),
        *(
            (f"{axis}_inertial_km", Quantity(
                "planetary_state", f"{axis}_inertial_km", "km",
                f"Planetary native inertial position {axis.upper()} component",
                True, True,
            ))
            for axis in "xyz"
        ),
        *(
            (f"v{axis}_inertial_km_s", Quantity(
                "planetary_state", f"v{axis}_inertial_km_s", "km/s",
                f"Planetary native inertial velocity {axis.upper()} component",
                True, True,
            ))
            for axis in "xyz"
        ),
        ("altitude_km", Quantity(
            "planetary_state", "altitude_km", "km", "Planetary primary-relative altitude", True, True
        )),
        *(
            (f"accel_{axis}_inertial_km_s2", Quantity(
                "planetary_thrust", f"accel_{axis}_inertial_km_s2", "km/s^2",
                f"Interval-averaged applied acceleration along planetary inertial {axis.upper()}", True, True,
            ))
            for axis in "xyz"
        ),
    )
}
_UNITS = {
    "1": ("dimensionless", 1),
    "K": ("temperature", 1),
    "W": ("power", 1),
    "Wh": ("energy", 3600),
    "J": ("energy", 1),
    "m^2": ("area", 1),
    "W/m^2": ("heat_flux", 1),
    "J/m^2": ("energy_per_area", 1),
    "s": ("time", 1),
    "km": ("length", 1000),
    "m": ("length", 1),
    "km/s": ("speed", 1000),
    "m/s": ("speed", 1),
    "km/s^2": ("acceleration", 1000),
    "m/s^2": ("acceleration", 1),
}


def _object(properties, required):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def operation_schema():
    """The same input contract serves Python, CLI and protocol adapters."""
    label = {"type": "string", "minLength": 1, "maxLength": 160}
    number = {"type": "number", "minimum": -1e300, "maximum": 1e300}
    quantity = {"type": "string", "enum": sorted(QUANTITIES)}
    quantities = {"type": "array", "items": quantity, "minItems": 1, "maxItems": len(QUANTITIES),
                  "uniqueItems": True}
    units = {"type": "string", "enum": sorted(_UNITS)}
    reference = _object({
        "source": {**label, "description": "Attribution for a supplied value; e.g. user question or dataset identifier."},
        "value": number, "units": units, "quantity_id": quantity, "object_id": label,
        "component_id": label,
        "frame": label, "frame_model": label, "epoch_jd_utc": number,
        "central_body": label, "origin_center_id": {"type": "integer", "minimum": -2147483648, "maximum": 2147483647},
        "inertial_axes": label,
    }, ("source", "value", "units", "quantity_id", "object_id", "epoch_jd_utc"))
    variants = {
        "describe": ({}, ()),
        "exact": ({"time_s": number, "sample_index": {"type": "integer", "minimum": 0, "maximum": 2**63 - 1}}, ()),
        "nearest": ({"time_s": number, "tie": {"enum": ["earlier", "later"]},
                     "max_separation_s": {"type": "number", "minimum": 0}}, ("time_s", "tie")),
        "bracket": ({"time_s": number}, ("time_s",)),
        "extremum": ({"start_s": number, "stop_s": number, "direction": {"enum": ["min", "max"]},
                      "tie": {"enum": ["earlier", "later"]}}, ("direction", "tie")),
        "difference": ({"time_s": number, "reference": reference, "output_units": units,
                        "order": {"enum": ["reference_minus_saved", "saved_minus_reference"]}},
                       ("time_s", "output_units", "order")),
    }
    options = []
    for name, (fields, required) in variants.items():
        props = {"operation": {"const": name}, "object_id": label, "component_id": label,
                 "quantity_ids": quantities, **fields}
        if name in {"extremum", "difference"}:
            props["quantity_ids"] = {**quantities, "maxItems": 1}
        required = ["operation", *required, *([] if name == "describe" else ["quantity_ids"])]
        option = _object(props, required)
        if name == "exact":
            option["oneOf"] = [{"required": ["time_s"]}, {"required": ["sample_index"]}]
        options.append(option)
    return {"oneOf": options}


class _Unavailable(Exception):
    def __init__(self, code, action, **facts):
        self.detail = {"code": code, "action": action, "facts": facts}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _rows(workspace, sql, parameters=(), *, limit=2):
    result = workspace.query(sql, parameters, max_rows=limit)
    if result.truncated:
        raise _Unavailable("retrieval_incomplete", "Narrow the requested object, quantity or interval.")
    return result.rows


def _source(workspace, columns):
    fields = ("run_id", "oel_version", "review_schema_version", "config_sha256", "config_json")
    if not set(fields) <= columns.get("run_metadata", set()):
        raise _Unavailable("run_provenance_unavailable", "Select an identity-bound OEL run review store.")
    rows = _rows(workspace, "SELECT " + ", ".join(fields) + " FROM run_metadata LIMIT 2")
    if len(rows) != 1:
        raise _Unavailable("run_provenance_unavailable", "Select a review store for one OEL run.")
    record = rows[0]
    raw = record.pop("config_json")
    if not isinstance(raw, str) or hashlib.sha256(raw.encode()).hexdigest() != record["config_sha256"]:
        raise _Unavailable("configuration_identity_mismatch", "Restore the verified source review store.")
    try:
        initial = json.loads(raw)["simulator"].get("initial_jd_utc")
    except (KeyError, TypeError, AttributeError, ValueError):
        initial = None
    return {**record, "database": workspace.evidence_identity(),
            "schema_file": workspace.source_schema_record(),
            "initial_epoch_jd_utc": initial if _finite(initial) and initial > 0 else None}


def _frame(workspace, columns, object_id):
    def lookup(table, wanted, where="", parameters=()):
        fields = [name for name in wanted if name in columns.get(table, ())]
        if not fields:
            return {}
        rows = _rows(workspace, f"SELECT {', '.join(fields)} FROM {table} {where} LIMIT 2", parameters)
        return rows[0] if len(rows) == 1 else {}

    # Native non-Earth runs retain their body-centred state in a separate
    # table.  Resolve the environment and the per-sample identity together;
    # neither a bare ``planetary_inertial`` label nor a single environment row
    # is enough to establish what the coordinates mean.  The writer stores
    # these values as SQLite REALs, so receipts state the numeric precision
    # explicitly instead of making downstream consumers infer it from a
    # column name.
    planetary_state_columns = columns.get("planetary_state", set())
    planetary_environment_columns = columns.get("planetary_environment", set())
    if planetary_state_columns:
        required_state = {"object_id", "origin_center_id", "inertial_axes"}
        required_environment = {"central_body", "origin_center_id", "inertial_axes"}
        if required_state <= planetary_state_columns and required_environment <= planetary_environment_columns:
            environment_rows = _rows(
                workspace,
                "SELECT central_body, origin_center_id, inertial_axes FROM planetary_environment LIMIT 2",
            )
            state_rows = _rows(
                workspace,
                "SELECT DISTINCT origin_center_id, inertial_axes FROM planetary_state WHERE object_id = ? LIMIT 2",
                (object_id,),
            )
            if len(environment_rows) != 1:
                raise _Unavailable(
                    "planetary_coordinate_metadata_missing",
                    "Select a planetary review store with one explicit environment identity.",
                    environment_rows=len(environment_rows),
                )
            environment = environment_rows[0]
            if (not isinstance(environment["origin_center_id"], int)
                    or any(not isinstance(environment[key], str) or not environment[key].strip()
                           for key in ("central_body", "inertial_axes"))):
                raise _Unavailable(
                    "planetary_coordinate_metadata_missing",
                    "Restore the recorded central body, origin and inertial axes.",
                    environment=environment,
                )
            if len(state_rows) > 1:
                raise _Unavailable(
                    "conflicting_coordinate_metadata",
                    "Select a planetary object whose saved samples share one origin and inertial-axis definition.",
                    object_id=object_id,
                    samples=state_rows,
                )
            if state_rows and (
                state_rows[0]["origin_center_id"] != environment["origin_center_id"]
                or state_rows[0]["inertial_axes"] != environment["inertial_axes"]
            ):
                raise _Unavailable(
                    "conflicting_coordinate_metadata",
                    "Restore the planetary review store with matching state and environment coordinate metadata.",
                    object_id=object_id,
                    state=state_rows[0],
                    environment=environment,
                )
            state_frame = lookup("object_state_frame", ("state_frame",), "WHERE object_id = ?", (object_id,))
            return {
                "frame": state_frame.get("state_frame") or "planetary_inertial",
                "frame_model": None,
                "time_scale_model": None,
                "central_body": environment["central_body"],
                "origin_center_id": environment["origin_center_id"],
                "inertial_axes": environment["inertial_axes"],
                "precision": "float64",
                "provenance": {
                    "kind": "planetary_native_state",
                    "environment": environment,
                },
            }
        raise _Unavailable(
            "planetary_coordinate_metadata_missing",
            "Select a planetary review store with central-body and inertial-axis provenance.",
            missing_environment_columns=sorted(required_environment - planetary_environment_columns),
            missing_state_columns=sorted(required_state - planetary_state_columns),
        )

    label = lookup("object_state_frame", ("state_frame",), "WHERE object_id = ?", (object_id,))
    frame = lookup("frame_provenance", ("model", "legacy_frame_model", "time_scale_model",
                                         "polar_motion_applied", "nutation_corrections_applied"))
    propagation = lookup("object_propagation", ("native_frame", "output_frame", "state_history_frame",
                                                "frame_transform"), "WHERE object_id = ?", (object_id,))
    value = label.get("state_frame")
    alternate = propagation.get("state_history_frame")
    if value and alternate and value.casefold() != alternate.casefold():
        raise _Unavailable("conflicting_frame_metadata", "Inspect the recorded frame and propagation provenance.",
                           state_frame=value, propagation_frame=alternate)
    return {"frame": value or alternate, "frame_model": frame.get("model") or frame.get("legacy_frame_model"),
            "time_scale_model": frame.get("time_scale_model"), "provenance": {**frame, **propagation}}


def _scientific_metadata(workspace, ids):
    """Bind requested units to the frozen sidecar, distinguishing absent from unreadable."""
    def invalid(field):
        return _Unavailable("invalid_schema_metadata", "Restore the recorded review schema.json.", field=field)

    from_sidecar = type(workspace) is ReviewWorkspace
    if from_sidecar:
        # Generic schema discovery tolerates malformed JSON as missing metadata.
        # Scientific reads cannot silently discard a potential unit conflict.
        raw = workspace.source_schema_bytes()
        if raw is None:
            return {}
        try:
            schema = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            if not isinstance(schema, dict):
                raise invalid("schema.json")
        except (ValueError, RecursionError) as exc:
            raise invalid("schema.json") from exc
    else:
        schema = workspace.schema()
    if not isinstance(schema, Mapping) or not isinstance(schema.get("tables", {}), Mapping):
        raise invalid("tables")

    try:
        legacy = _recognized_legacy_oel_schema(schema) is not None
    except (ValueError, RecursionError) as exc:
        raise invalid("schema_version") from exc

    tables = schema.get("tables", {})
    requested = dict.fromkeys(QUANTITIES[key].table for key in ids)
    metadata = {}
    for table in requested:
        entry = tables.get(table, {})
        if not isinstance(entry, Mapping) or not isinstance(entry.get("columns", []), list):
            raise invalid(f"tables.{table}.columns")
        for column in entry.get("columns", []):
            name = column.get("name") if isinstance(column, Mapping) else None
            if not isinstance(name, str) or not name.strip() or (table, name) in metadata:
                raise invalid(f"tables.{table}.columns.name")
            for key in ("unit", "effective_unit", "stored_unit", "unit_provenance"):
                if column.get(key) is not None and not isinstance(column[key], str):
                    raise invalid(f"tables.{table}.columns.{key}")
            if "unit_corrected" in column and not isinstance(column["unit_corrected"], bool):
                raise invalid(f"tables.{table}.columns.unit_corrected")
            # A custom workspace can supply an already corrected reader view.
            # A flag in the raw file never authorizes conflicting declarations.
            declarations = {column[key] for key in ("unit", "effective_unit", "stored_unit") if key in column}
            corrected_view = legacy and not from_sidecar and column.get("unit_corrected")
            if len(declarations) > 1 and not corrected_view:
                raise invalid(f"tables.{table}.columns.unit")
            metadata[table, name] = column

    if from_sidecar and legacy:
        # Old writers emitted only "unit". Preserve any explicit aliases
        # instead of replacing them with fields derived from that one key.
        try:
            repaired = _effective_legacy_schema(schema).get("tables", {})
        except (ValueError, RecursionError) as exc:
            raise invalid("schema.json") from exc
        for table in requested:
            for column in repaired.get(table, {}).get("columns", []):
                key = (table, column["name"])
                original = metadata[key]
                if "stored_unit" not in original and "effective_unit" not in original:
                    metadata[key] = column
    return metadata


def _catalog(workspace, columns, ids, object_id):
    # Read sidecar units after the database inventory and run provenance checks.
    stored = _scientific_metadata(workspace, ids)
    result = {}
    table_has_rows = {}
    for identifier in ids:
        q = QUANTITIES[identifier]
        metadata = stored.get((q.table, q.column), {})
        stored_units = metadata.get("stored_unit", metadata.get("unit"))
        effective_units = metadata.get("effective_unit", metadata.get("unit", stored_units))
        table_columns = columns.get(q.table, set())
        required = {"time_s", "object_id", q.column}
        if q.identity_column:
            required.add(q.identity_column)
        if q.table == "object_state" or q.table == "object_orbital_elements":
            required.add("sample_index")
        available = required <= table_columns
        if available:
            # A catalog only needs to distinguish an empty table from one with
            # recorded evidence.  Keep this bounded and cache it because a
            # source table commonly contributes several quantities.
            if q.table not in table_has_rows:
                query = f"SELECT 1 AS present FROM {q.table}"
                args = ()
                if object_id is not None:
                    query += " WHERE object_id = ?"
                    args = (object_id,)
                table_has_rows[q.table] = bool(_rows(workspace, query + " LIMIT 1", args))
        availability = (
            "column_unavailable"
            if not available
            else "column_present_no_rows"
            if not table_has_rows[q.table]
            else "column_present"
        )
        result[identifier] = {
            "definition": q.definition, "units": q.units, "value_type": "finite_number",
            "table": q.table, "column": q.column, "frame_dependent": q.frame_dependent,
            "origin_dependent": q.origin_dependent,
            "identity_column": q.identity_column,
            "identity_kind": q.identity_kind,
            "identity_required": bool(q.identity_column),
            "coordinate_kind": "planetary_native" if q.origin_dependent else "earth_or_frame_neutral",
            # ``recorded_unit`` remains the compatibility field and now means
            # the effective unit used for the read. Legacy OEL sidecars expose
            # the untouched value separately so a repaired unit never hides
            # its provenance. Unrecognized/caller-owned metadata is left
            # untouched and therefore continues to report conflicts here.
            "recorded_unit": effective_units,
            "effective_unit": effective_units,
            "stored_unit": stored_units,
            "unit_provenance": metadata.get("unit_provenance", "sidecar"),
            "unit_corrected": bool(metadata.get("unit_corrected", False)),
            "availability": ("metadata_conflict" if effective_units and effective_units != q.units else availability),
            "value_origin": "recorded_simulation_review",
        }
    return result


def _selection(workspace, source, request, catalog, frame, object_id, columns):
    operation = request["operation"]
    quantities = [QUANTITIES[key] for key in request["quantity_ids"]]
    table = quantities[0].table
    if any(q.table != table for q in quantities):
        raise _Unavailable("mixed_quantity_sources", "Select each source table separately at the same recorded sample.")
    identity_columns = {q.identity_column for q in quantities if q.identity_column}
    identity_kinds = {q.identity_kind for q in quantities if q.identity_kind}
    if len(identity_columns) > 1 or len(identity_kinds) > 1:
        raise _Unavailable("mixed_component_sources", "Select quantities from one component ledger at a time.")
    identity_column = next(iter(identity_columns), None)
    component_id = request.get("component_id")
    if identity_column and not component_id:
        raise _Unavailable(
            "component_ambiguous",
            f"Choose the recorded {next(iter(identity_kinds), 'component')} identity for this ledger.",
            object_id=object_id,
            identity_column=identity_column,
        )
    if component_id and not identity_column:
        raise _Unavailable("component_not_applicable", "This quantity is not keyed by a component identity.")
    if any(c["availability"] != "column_present" for c in catalog.values()):
        raise _Unavailable("quantity_unavailable", "Inspect the registered quantity's recorded columns and metadata.",
                           availability={key: c["availability"] for key, c in catalog.items()})
    table_columns = columns.get(table, set())
    has_sample_index = "sample_index" in table_columns
    # Enumerate alternatives only on a miss. A distinct inventory scans the
    # entire history and can exhaust the query budget before an indexed read.
    if identity_column and not _rows(
        workspace,
        f"SELECT 1 FROM {table} WHERE object_id = ? AND {identity_column} = ? LIMIT 1",
        (object_id, component_id),
    ):
        component_rows = _rows(
            workspace,
            f"SELECT DISTINCT {identity_column} AS component_id FROM {table} "
            "WHERE object_id = ? ORDER BY component_id",
            (object_id,),
            limit=1024,
        )
        raise _Unavailable(
            "component_not_recorded",
            f"Choose a recorded {next(iter(identity_kinds), 'component')} identity.",
            object_id=object_id,
            component_id=component_id,
            available_component_ids=[row["component_id"] for row in component_rows],
        )
    fields_list = ["object_id", "time_s", *(q.column for q in quantities)]
    if identity_column:
        fields_list.insert(1, f"{identity_column} AS component_id")
    if has_sample_index:
        fields_list.insert(1, "sample_index")
    if any(q.origin_dependent for q in quantities):
        # Keep the row self-describing as well as the receipt-level context.
        # Older stores may lack one of the coordinate identity columns.
        fields_list.extend(field for field in ("origin_center_id", "inertial_axes") if field in table_columns)
    fields = ", ".join(fields_list)
    base = f"SELECT {fields} FROM {table} WHERE object_id = ?"
    base_parameters: list[Any] = [object_id]
    if identity_column:
        base += f" AND {identity_column} = ?"
        base_parameters.append(component_id)

    ascending_order = "time_s ASC, sample_index ASC" if has_sample_index else "time_s ASC"
    descending_order = "time_s DESC, sample_index ASC" if has_sample_index else "time_s DESC"

    def sample(where, value, order=ascending_order):
        rows = _rows(workspace, f"{base} AND {where} ORDER BY {order} LIMIT 2", (*base_parameters, value))
        if len(rows) == 2 and rows[0]["time_s"] == rows[1]["time_s"]:
            raise _Unavailable("ambiguous_sample", "Choose an explicit recorded sample index.",
                               time_s=rows[0]["time_s"], object_id=object_id)
        return rows[0] if rows else None

    def neighbors(time):
        before = sample("time_s <= ?", time, descending_order)
        after = sample("time_s >= ?", time)
        return [r for r in (before, after if after != before else None) if r is not None]

    scope = {"kind": "saved_samples", "object_id": object_id}
    if identity_column:
        scope.update(component_id=component_id, identity_column=identity_column,
                     identity_kind=next(iter(identity_kinds), None))
    if operation == "extremum":
        start, stop = request.get("start_s"), request.get("stop_s")
        if start is not None and stop is not None and start > stop:
            raise ValueError("start_s must be at or before stop_s")
        where, args = " WHERE object_id = ?", [object_id]
        if identity_column:
            where += f" AND {identity_column} = ?"
            args.append(component_id)
        for value, condition in ((start, "time_s >= ?"), (stop, "time_s <= ?")):
            if value is not None:
                where += " AND " + condition
                args.append(value)
        column = quantities[0].column
        summary = _rows(workspace, f"SELECT COUNT(*) AS samples, COUNT({column}) AS values_present, "
                        f"MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
                        f"MIN({column}) AS minimum, MAX({column}) AS maximum FROM {table}{where}", args)[0]
        if summary["samples"] and (summary["values_present"] != summary["samples"] or
                                   not all(_finite(summary[k]) for k in ("minimum", "maximum"))):
            raise _Unavailable("incomplete_quantity", "Select an interval with finite recorded values for every sample.",
                               samples=summary["samples"], values_present=summary["values_present"])
        direction = "ASC" if request["direction"] == "min" else "DESC"
        tie = "ASC" if request["tie"] == "earlier" else "DESC"
        tie_order = ", sample_index ASC" if has_sample_index else ""
        rows = _rows(workspace, f"SELECT {fields} FROM {table}{where} "
                     f"ORDER BY {column} {direction}, time_s {tie}{tie_order} LIMIT 1", args)
        scope.update(start_s=start, stop_s=stop, inclusive=True, tie=request["tie"], **summary)
    elif operation in {"exact", "difference"}:
        if "sample_index" in request:
            if not has_sample_index:
                raise _Unavailable(
                    "sample_index_unavailable",
                    "Select an exact recorded time for this quantity; its source table has no sample index.",
                    table=table,
                )
            rows = _rows(workspace, f"{base} AND sample_index = ? LIMIT 2",
                         (*base_parameters, request["sample_index"]))
            if len(rows) > 1:
                raise _Unavailable("ambiguous_sample", "Inspect the duplicate recorded sample identity.")
            if not rows and operation == "exact":
                raise _Unavailable("sample_not_recorded", "Choose a saved sample index.",
                                   object_id=object_id, sample_index=request["sample_index"])
        else:
            time = request["time_s"]
            row = sample("time_s = ?", time)
            if row is None:
                adjacent = neighbors(time)
                raise _Unavailable("epoch_not_recorded", "Choose a saved sample or request a separately validated run.",
                                   object_id=object_id, requested_time_s=time,
                                   neighbor_times_s=[r["time_s"] for r in adjacent])
            rows = [row]
    else:
        time = request["time_s"]
        rows = neighbors(time)
        if operation == "nearest" and rows:
            sign = 1 if request["tie"] == "earlier" else -1
            row = min(rows, key=lambda r: (abs(r["time_s"] - time), sign * r["time_s"]))
            distance = abs(row["time_s"] - time)
            if distance > request.get("max_separation_s", math.inf):
                raise _Unavailable("nearest_outside_tolerance", "Choose a different epoch or explicitly revise the tolerance.",
                                   nearest_time_s=row["time_s"], separation_s=distance)
            rows = [row]
            scope.update(separation_s=distance, sample_minus_requested_s=row["time_s"] - time,
                         tie=request["tie"])
        elif operation == "bracket" and rows and not (rows[0]["time_s"] <= time <= rows[-1]["time_s"]):
            raise _Unavailable("bracket_unavailable", "Choose a time within the saved sample interval.",
                               requested_time_s=time, neighbor_times_s=[r["time_s"] for r in rows])
    if not rows:
        raise _Unavailable("no_matching_samples", "Inspect the run's recorded object, quantities and time coverage.")
    initial = source["initial_epoch_jd_utc"]
    for row in rows:
        if not _finite(row["time_s"]) or not all(_finite(row[q.column]) for q in quantities):
            raise _Unavailable("incomplete_quantity", "Inspect the missing or nonfinite recorded sample values.")
        if any(q.origin_dependent for q in quantities):
            if (frame.get("central_body") is None
                    or not all(field in row for field in ("origin_center_id", "inertial_axes"))):
                raise _Unavailable(
                    "planetary_coordinate_metadata_missing",
                    "Select a planetary native-state row with explicit origin and inertial axes.",
                )
            if (
                row["origin_center_id"] != frame.get("origin_center_id")
                or row["inertial_axes"] != frame.get("inertial_axes")
            ):
                raise _Unavailable(
                    "conflicting_coordinate_metadata",
                    "Select a planetary native-state row matching its recorded environment identity.",
                    row_origin_center_id=row["origin_center_id"],
                    context_origin_center_id=frame.get("origin_center_id"),
                    row_inertial_axes=row["inertial_axes"],
                    context_inertial_axes=frame.get("inertial_axes"),
                )
            row.update(
                central_body=frame.get("central_body"),
                precision=frame.get("precision"),
            )
        row["epoch_jd_utc"] = initial + row["time_s"] / 86400 if initial is not None else None
        row["sample_sha256"] = _sha(row)
    if operation == "difference":
        return _difference(request, rows[0], quantities[0], frame), scope
    return rows, scope


def _difference(request, row, quantity, frame):
    reference = request.get("reference")
    if reference is None:
        raise _Unavailable("reference_missing", "Supply the attributed reference value, units, object, coordinate context and epoch.")
    quantity_id = str(request["quantity_ids"][0])
    if reference["quantity_id"] not in {quantity_id, quantity.column} or reference["object_id"] != row["object_id"]:
        raise _Unavailable("reference_quantity_mismatch", "Supply a reference for the same physical quantity and object.")
    if quantity.identity_column:
        if reference.get("component_id") != row.get("component_id"):
            raise _Unavailable(
                "reference_component_mismatch",
                f"Supply a reference for the same recorded {quantity.identity_kind or 'component'}.",
                saved_component_id=row.get("component_id"),
                reference_component_id=reference.get("component_id"),
            )
    if row["epoch_jd_utc"] is None:
        raise _Unavailable("epoch_metadata_missing", "Select a run with a recorded absolute UTC epoch.")
    if reference["epoch_jd_utc"] != row["epoch_jd_utc"]:
        raise _Unavailable("reference_epoch_mismatch", "Supply a reference at the selected saved UTC epoch.",
                           saved_epoch_jd_utc=row["epoch_jd_utc"])
    if quantity.origin_dependent:
        # A planetary position, velocity, or altitude is not portable on its
        # numeric value alone.  Require the physical identity components in
        # the caller-supplied operand and compare them to the source
        # environment before doing unit arithmetic.  Numeric precision stays
        # source provenance: an independently supplied reference may use a
        # different representation without changing its physical frame.
        required_context = ("central_body", "origin_center_id", "inertial_axes")
        missing = [field for field in required_context if reference.get(field) in (None, "")]
        if missing or any(frame.get(field) in (None, "") for field in required_context):
            raise _Unavailable(
                "reference_coordinate_context_missing" if missing else "coordinate_context_missing",
                "Supply explicit central body, origin_center_id and inertial_axes for both operands.",
                missing=missing,
                saved_context={field: frame.get(field) for field in required_context},
            )
        mismatches = {
            field: {"saved": frame.get(field), "reference": reference.get(field)}
            for field in required_context
            if frame.get(field) != reference.get(field)
        }
        if mismatches:
            code = "reference_origin_mismatch" if "origin_center_id" in mismatches else "reference_coordinate_context_mismatch"
            raise _Unavailable(
                code,
                "Supply reference evidence from the same planetary body, origin and inertial axes.",
                mismatches=mismatches,
            )
        # Planetary stores identify their native inertial axes directly.  If a
        # caller also supplies the legacy frame fields, honor them; otherwise
        # the explicit native context above is the complete frame identity.
        if reference.get("frame") and frame.get("frame") and reference["frame"].casefold() != frame["frame"].casefold():
            raise _Unavailable("reference_frame_mismatch", "Supply reference evidence in the saved planetary frame.")
        if reference.get("frame_model") and frame.get("frame_model") and reference["frame_model"].casefold() != frame["frame_model"].casefold():
            raise _Unavailable("reference_frame_mismatch", "Supply reference evidence in the saved planetary frame model.")
    elif quantity.frame_dependent:
        if not all((frame["frame"], frame["frame_model"], reference.get("frame"), reference.get("frame_model"))):
            raise _Unavailable("frame_metadata_missing", "Supply the recorded and reference frame and frame model.")
        if (reference["frame"].casefold(), reference["frame_model"].casefold()) != (
            frame["frame"].casefold(), frame["frame_model"].casefold()
        ):
            raise _Unavailable("reference_frame_mismatch", "Supply reference evidence in the saved frame and frame model.")
    dimension, saved_scale = _UNITS[quantity.units]
    ref_dimension, ref_scale = _UNITS[reference["units"]]
    output_dimension, output_scale = _UNITS[request["output_units"]]
    if dimension != ref_dimension or dimension != output_dimension:
        raise _Unavailable("incompatible_units", "Choose units of the same dimension as the recorded quantity.")
    saved = row[quantity.column] * (saved_scale / output_scale)
    supplied = reference["value"] * (ref_scale / output_scale)
    difference = supplied - saved if request["order"] == "reference_minus_saved" else saved - supplied
    if not all(map(_finite, (saved, supplied, difference))):
        raise _Unavailable("nonfinite_derivation", "Check operand magnitudes and output units.")
    return [{**row, "difference": difference, "difference_units": request["output_units"],
             "operand_order": request["order"], "saved_in_output_units": saved,
             "reference_in_output_units": supplied, "reference": {**reference, "verification": "caller_supplied"}}]


def scientific_evidence(workspace, request):
    """Read one operation from a bound snapshot and return a portable receipt."""
    from jsonschema import Draft202012Validator

    if not Draft202012Validator(operation_schema()).is_valid(request):
        raise ValueError("Invalid scientific evidence request. Inspect the operation schema.")
    # JSON strictness rejects NaN and Infinity even on direct Python calls.
    request = json.loads(json.dumps(request, allow_nan=False))
    result = {"schema": CONTRACT, "request": request, "status": "available", "rows": [],
              "limitations": ["Saved simulation evidence", "No interpolation or continuous-time inference"]}
    try:
        workspace.freeze_source()
        if workspace.has_live_wal():
            raise _Unavailable("review_store_unsettled", "Wait for the source writer to checkpoint and complete.")
        columns = {table: {c["name"] for c in fields} for table, fields in workspace.table_columns().items()}
        result["source"] = _source(workspace, columns)
        ids = request.get("quantity_ids", sorted(QUANTITIES))
        objects = _rows(workspace, "SELECT object_id FROM objects ORDER BY object_id", limit=1024)
        object_ids = [r["object_id"] for r in objects]
        result["objects"] = object_ids
        object_id = request.get("object_id")
        if object_id is None and len(object_ids) == 1:
            object_id = object_ids[0]
        result["quantities"] = _catalog(workspace, columns, ids, object_id)
        if object_id is None and request["operation"] != "describe":
            raise _Unavailable("object_ambiguous", "Choose the exact object from the recorded inventory.", objects=object_ids)
        if object_id is not None and object_id not in object_ids:
            raise _Unavailable("object_not_recorded", "Choose an object from the recorded inventory.", objects=object_ids)
        if object_id is not None:
            if any(QUANTITIES[key].frame_dependent for key in ids):
                result["coordinate_context"] = _frame(workspace, columns, object_id)
            else:
                result["coordinate_context"] = {
                    "frame": None,
                    "frame_model": None,
                    "time_scale_model": None,
                    "provenance": {"kind": "frame_independent_quantity"},
                }
        if request["operation"] != "describe":
            result["rows"], result["sampling"] = _selection(
                workspace, result["source"], request, result["quantities"], result["coordinate_context"], object_id, columns
            )
    except _Unavailable as exc:
        result.update(status="unavailable", blocker=exc.detail)
    except ReviewQueryError as exc:
        code = getattr(exc, "code", "query_failed")
        result.update(status="unavailable", blocker={"code": code, "facts": {},
                      "action": "Inspect the recorded schema or narrow the evidence request."})
    except SecureReadChanged:
        result.update(status="unavailable", blocker={"code": "evidence_changed", "facts": {},
                      "action": "Reopen and verify the accepted evidence identity."})
    except ReviewStoreNotFoundError:
        result = {"schema": CONTRACT, "request": request, "status": "unavailable", "rows": [],
                  "blocker": {"code": "review_source_unavailable", "facts": {},
                              "action": "Open an intact, settled review store."}}
    else:
        if result["rows"]:
            result["row_count"] = len(result["rows"])
    try:
        if "source" in result:
            workspace.assert_source_unchanged()
    except SecureReadChanged:
        result = {"schema": CONTRACT, "request": request, "status": "unavailable", "rows": [],
                  "blocker": {"code": "evidence_changed", "facts": {},
                              "action": "Reopen and verify the accepted evidence identity."}}
    return {**result, "receipt_sha256": _sha(result)}


def read_scientific_evidence(path, request, *, protected=None):
    """Open the normal review-store entry point and close its source handles."""
    try:
        with ReviewWorkspace.open(path, protected=protected) as workspace:
            return scientific_evidence(workspace, request)
    except ReviewStoreNotFoundError:
        result = {"schema": CONTRACT, "request": request, "status": "unavailable", "rows": [],
                  "blocker": {"code": "review_store_missing", "facts": {},
                              "action": "Select a completed run with recorded review evidence."}}
        return {**result, "receipt_sha256": _sha(result)}

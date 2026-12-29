"""Canonical scientific identities for OEL review stores.

The review writer owns the database schema and the scientific query semantics.
This module deliberately stays below that layer: it reads a frozen SQLite
snapshot, gives every supported SQLite value a versioned representation, and
keeps operational values out of the scientific digest.  The raw database
digest remains available to callers as a custody identity; the semantic
digest is the identity used for a relocated or regenerated review store.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

SEMANTIC_SCHEMA = "oel.review.semantic-fingerprint.v1"
CHECKPOINT_SCHEMA = "oel.review.numerical-checkpoints.v1"
DEFAULT_ABSOLUTE_TOLERANCE = 1.0e-9
DEFAULT_RELATIVE_TOLERANCE = 1.0e-9


class UnsupportedEvidenceValue(ValueError):
    """Raised when a review store contains a value we cannot compare safely."""


_VOLATILE_NAMES = frozenset(
    {
        "runid",
        "executionid",
        "attemptid",
        "receiptid",
        "reviewid",
        "outputdir",
        "outputpath",
        "reviewpath",
        "artifactpath",
        "artifactdir",
        "createdat",
        "createdutc",
        "createdtimestamp",
        "updatedat",
        "updatedutc",
        "updatedtimestamp",
        "generatedat",
        "generatedutc",
        "generatedtimestamp",
        "startedat",
        "startedutc",
        "completedat",
        "completedutc",
        "walltimes",
        "walltime",
        "cputime",
        "elapsedseconds",
        "host",
        "hostname",
        "processid",
        "pid",
        "mtime",
        "mtimens",
    }
)

_METADATA_TABLE_NAMES = frozenset(
    {
        "runmetadata",
        "executionmetadata",
        "receiptmetadata",
        "manifest",
        "runmanifest",
    }
)

# These columns describe the execution/provenance envelope rather than the
# scientific rows written by the solver.  Study and input identities are
# carried by the executable receipt separately; keeping their regenerated
# paths, config serialization and report inventories in the review digest
# would make a clean-room handoff look scientifically different.
_TABLE_OPERATIONAL_NAMES = {
    "runmetadata": frozenset(
        {
            "configpath",
            "configsha256",
            "configjson",
            "summaryjsonpath",
            "runlogjsonpath",
        }
    ),
    "workflowmetadata": frozenset({"sourceconfig"}),
    "workflowartifacts": frozenset({"path", "pathexists", "sizebytes", "sha256"}),
}

_PATH_NAME_PARTS = (
    "path",
    "file",
    "directory",
    "dir",
    "root",
    "locator",
    "uri",
    "artifact",
)

_PATH_NAME_RE = re.compile("|".join(map(re.escape, _PATH_NAME_PARTS)))
_JSON_NAME_SUFFIXES = ("json", "config", "payload", "document", "metadata")
_ABSOLUTE_PATH_RE = re.compile(r"^(?:/|[A-Za-z]:[\\/]|\\\\)")


def _normal_name(value: Any) -> str:
    # Schema keys and columns are predominantly ASCII identifiers.
    text = str(value).casefold().replace("_", "")
    if text.isascii() and text.isalnum():
        return text
    return re.sub(r"[^a-z0-9]", "", text)


def is_volatile_column(table: str, column: str) -> bool:
    """Return whether a column is local execution metadata.

    The allowlist is intentionally exact.  Generic names such as ``epoch`` or
    ``time_s`` are scientific values and must never be discarded merely
    because they contain a time-like word.
    """

    normalized = _normal_name(column)
    table_name = _normal_name(table)
    if normalized in _TABLE_OPERATIONAL_NAMES.get(table_name, ()):
        return True
    if normalized in _VOLATILE_NAMES:
        return True
    if table_name in _METADATA_TABLE_NAMES and normalized in {
        "timestamp",
        "time",
        "date",
        "path",
        "sourcepath",
        "machine",
        "environmentid",
    }:
        return True
    return False


def is_path_column(column: str) -> bool:
    """Return whether a column's value is a locator rather than science."""

    normalized = _normal_name(column)
    return _PATH_NAME_RE.search(normalized) is not None


def normalize_path_text(value: str, output_dir: Path | None = None) -> str:
    """Normalize an operational path without exposing the host layout.

    Paths under the output root use a portable root token.  Other absolute
    paths retain only their basename; the path is operational metadata and is
    not allowed to make an otherwise equivalent review store different.
    Relative paths use POSIX separators so Windows and POSIX producers agree.
    """

    text = str(value)
    if not text:
        return text
    candidate = Path(text)
    if candidate.is_absolute() or _ABSOLUTE_PATH_RE.match(text):
        try:
            if output_dir is not None:
                root = output_dir.resolve()
                resolved = candidate.resolve()
                relative = resolved.relative_to(root)
                return "<OUTPUT_ROOT>" + ("/" + relative.as_posix() if str(relative) != "." else "")
        except (OSError, ValueError):
            pass
        # The basename is not a scientific identity either: a transfer can
        # legitimately rename ``original.yaml`` to ``resolved_study.yaml``.
        # Keep only the fact that this was an external absolute locator.
        return "<PATH>"
    return text.replace("\\", "/")


def _json_key_is_volatile(key: str) -> bool:
    normalized = _normal_name(key)
    return normalized in _VOLATILE_NAMES or normalized in {
        "timestamp",
        "outputdir",
        "outputpath",
        "reviewpath",
        "artifactpath",
    }


def _normalize_embedded(value: Any, output_dir: Path | None = None, *, key: str = "") -> Any:
    """Canonicalize JSON embedded in a review value."""

    if isinstance(value, Mapping):
        return {
            str(name): _normalize_embedded(item, output_dir, key=str(name))
            for name, item in sorted(value.items(), key=lambda item: str(item[0]))
            if not _json_key_is_volatile(str(name))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_embedded(item, output_dir, key=key) for item in value]
    if isinstance(value, Path):
        return normalize_path_text(str(value), output_dir)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedEvidenceValue("non-finite value is not a comparable scientific value")
        return {"float_hex": float(value).hex()}
    if isinstance(value, str):
        if is_path_column(key) or _ABSOLUTE_PATH_RE.match(value):
            return normalize_path_text(value, output_dir)
        return value
    raise UnsupportedEvidenceValue(f"unsupported embedded value type: {type(value).__name__}")


def canonical_cell(
    value: Any,
    *,
    table: str,
    column: str,
    output_dir: Path | None = None,
) -> Any:
    """Return a JSON-safe, type-preserving representation of one cell."""

    if is_volatile_column(table, column):
        return {"volatile": True}
    if value is None:
        return None
    if isinstance(value, bool):
        return {"bool": bool(value)}
    if isinstance(value, int):
        return {"int": str(value)}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedEvidenceValue(f"non-finite value in {table}.{column} cannot be compared safely")
        # Float hex preserves signed zero and all binary precision.  The
        # comparison layer applies numerical tolerances separately.
        return {"float_hex": float(value).hex()}
    if isinstance(value, bytes):
        return {"blob_hex": value.hex()}
    if isinstance(value, str):
        text = normalize_path_text(value, output_dir) if is_path_column(column) else value
        if _normal_name(column).endswith(_JSON_NAME_SUFFIXES):
            try:
                decoded = json.loads(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                decoded = None
            if decoded is not None:
                return {"json": _normalize_embedded(decoded, output_dir, key=column)}
        if _ABSOLUTE_PATH_RE.match(text):
            text = normalize_path_text(text, output_dir)
        return {"text": text}
    raise UnsupportedEvidenceValue(f"unsupported value type in {table}.{column}: {type(value).__name__}")


def canonical_row(
    row: Mapping[str, Any],
    columns: Sequence[Mapping[str, Any]],
    *,
    table: str,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        str(column["name"]): canonical_cell(
            row[str(column["name"])] if str(column["name"]) in row.keys() else None,
            table=table,
            column=str(column["name"]),
            output_dir=output_dir,
        )
        for column in columns
    }


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _table_names(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [str(row[0]) for row in rows]


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _table_columns(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = connection.execute(f"PRAGMA table_info({_quote_identifier(table)})").fetchall()
    return [
        {
            "name": str(row[1]),
            "type": str(row[2] or ""),
            "notnull": bool(row[3]),
            "primary_key": int(row[5]),
        }
        for row in rows
    ]


def _indexed_table_schema(schema: Mapping[str, Any], table: str) -> dict[str, Any]:
    """Provide a lookup-only view without changing the signed sidecar."""

    def indexed(columns):
        if not isinstance(columns, list):
            return columns
        by_name = {}
        for entry in columns:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            if type(name) is not str:
                # Retain the original lazy str() matching on irregular inputs.
                return columns
            by_name.setdefault(name, entry)  # The first match wins.
        return by_name

    result = {}
    columns = schema.get("columns")
    if isinstance(columns, Mapping):
        result["columns"] = {table: indexed(columns.get(table))}
    tables = schema.get("tables")
    if isinstance(tables, Mapping):
        section = tables.get(table)
        if isinstance(section, Mapping):
            result["tables"] = {table: {"columns": indexed(section.get("columns"))}}
    return result


def _schema_column_metadata(schema_payload: Mapping[str, Any], table: str, column: str) -> dict[str, Any]:
    """Find units/frames/tolerances in either supported sidecar layout."""

    containers: list[Any] = []
    columns = schema_payload.get("columns")
    if isinstance(columns, Mapping):
        containers.append(columns.get(table))
    tables = schema_payload.get("tables")
    if isinstance(tables, Mapping):
        table_value = tables.get(table)
        if isinstance(table_value, Mapping):
            containers.append(table_value.get("columns"))
    for container in containers:
        if isinstance(container, Mapping):
            candidate = container.get(column)
            if isinstance(candidate, Mapping):
                return dict(candidate)
        if isinstance(container, list):
            for candidate in container:
                if isinstance(candidate, Mapping) and str(candidate.get("name")) == column:
                    return dict(candidate)
    return {}


def _numeric_type(declared_type: str) -> bool:
    text = str(declared_type or "").upper()
    return any(token in text for token in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC"))


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    count = 0
    finite_count = 0
    missing_count = 0
    minimum: float | int | None = None
    maximum: float | int | None = None
    total = 0.0
    square_total = 0.0
    first: float | int | None = None
    last: float | int | None = None
    for value in values:
        if value is None:
            missing_count += 1
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        count += 1
        if isinstance(value, float) and not math.isfinite(value):
            continue
        number = float(value)
        if first is None:
            first = value
        last = value
        finite_count += 1
        minimum = value if minimum is None else min(minimum, value)
        maximum = value if maximum is None else max(maximum, value)
        total += number
        square_total += number * number
    mean = total / finite_count if finite_count else None
    rms = math.sqrt(square_total / finite_count) if finite_count else None
    return {
        "count": count,
        "finite_count": finite_count,
        "missing_count": missing_count,
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "rms": rms,
        "first": first,
        "last": last,
        "tolerance": {
            "absolute": DEFAULT_ABSOLUTE_TOLERANCE,
            "relative": DEFAULT_RELATIVE_TOLERANCE,
        },
    }


def _ordered_rows(
    connection: sqlite3.Connection, table: str, columns: Sequence[Mapping[str, Any]]
) -> Iterable[sqlite3.Row]:
    """Yield rows in a deterministic SQLite order without materializing them."""

    primary = sorted(
        (column for column in columns if int(column.get("primary_key", 0) or 0)),
        key=lambda column: int(column.get("primary_key", 0) or 0),
    )
    order_columns = primary or list(columns)
    order_sql = ", ".join(_quote_identifier(str(column["name"])) for column in order_columns)
    query = f"SELECT * FROM {_quote_identifier(table)}"
    if order_sql:
        query += f" ORDER BY {order_sql}"
    yield from connection.execute(query)


def _row_sort_key(
    row: Mapping[str, Any], columns: Sequence[Mapping[str, Any]], *, table: str, output_dir: Path | None
) -> bytes:
    return canonical_json_bytes(canonical_row(row, columns, table=table, output_dir=output_dir))


def iter_normalized_rows(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield canonical rows in a deterministic logical order."""

    # Primary-key order is the normal review-store order.  For tables without
    # a key SQLite's full-column order is deterministic for the supported
    # scalar values and keeps the common large-history path streaming.  Row
    # multiplicity is retained, including duplicate rows.
    fields = None
    plain_text = {}
    for row in _ordered_rows(connection, table, columns):
        if fields is None:
            # Plan from the actual result, including generated columns. Keep
            # reading the requested descriptors on each iteration so reordered,
            # repeated or missing fields retain canonical_row semantics.
            fields = {
                name: (key, is_volatile_column(table, name))
                for name, key in _row_positions(connection, row).items()
            }
        if not fields:
            yield canonical_row(row, columns, table=table, output_dir=output_dir)
            continue
        record = {}
        for column in columns:
            name = str(column["name"])
            field = fields.get(name)
            if field is None:
                record[name] = canonical_cell(None, table=table, column=name, output_dir=output_dir)
                continue
            key, volatile = field
            value = row[key]
            # As in _fingerprint_rows, specialize only native SQLite scalars.
            # Keep exceptional values, paths and JSON on the canonical path.
            if volatile:
                cell = {"volatile": True}
            elif value is None:
                cell = None
            elif type(value) is int:
                cell = {"int": str(value)}
            elif type(value) is float and math.isfinite(value):
                cell = {"float_hex": value.hex()}
            elif type(value) is str:
                if name not in plain_text:
                    plain_text[name] = not is_path_column(name) and not _normal_name(name).endswith(_JSON_NAME_SUFFIXES)
                if plain_text[name] and not _ABSOLUTE_PATH_RE.match(value):
                    cell = {"text": value}
                else:
                    cell = canonical_cell(value, table=table, column=name, output_dir=output_dir)
            else:
                cell = canonical_cell(value, table=table, column=name, output_dir=output_dir)
            record[name] = cell
        yield record


class _NumericAccumulator:
    """Streaming numeric checkpoint accumulator."""

    def __init__(self) -> None:
        self.count = 0
        self.finite_count = 0
        self.missing_count = 0
        self.minimum: float | int | None = None
        self.maximum: float | int | None = None
        self.total = 0.0
        self.square_total = 0.0
        self.first: float | int | None = None
        self.last: float | int | None = None

    def update(self, value: Any) -> None:
        if value is None:
            self.missing_count += 1
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        self.count += 1
        if isinstance(value, float) and not math.isfinite(value):
            return
        number = float(value)
        if self.first is None:
            self.first = value
        self.last = value
        self.finite_count += 1
        if self.minimum is None or value < self.minimum:
            self.minimum = value
        if self.maximum is None or value > self.maximum:
            self.maximum = value
        self.total += number
        self.square_total += number * number

    def finish(self) -> dict[str, Any]:
        mean = self.total / self.finite_count if self.finite_count else None
        rms = math.sqrt(self.square_total / self.finite_count) if self.finite_count else None
        return {
            "count": self.count,
            "finite_count": self.finite_count,
            "missing_count": self.missing_count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": mean,
            "rms": rms,
            "first": self.first,
            "last": self.last,
            "tolerance": {
                "absolute": DEFAULT_ABSOLUTE_TOLERANCE,
                "relative": DEFAULT_RELATIVE_TOLERANCE,
            },
        }


def _row_positions(connection, row):
    """Use actual SELECT * order, which may include generated columns."""
    if type(connection) is not sqlite3.Connection or connection.row_factory is not sqlite3.Row:
        return {}
    if type(row) is not sqlite3.Row:
        return {}
    keys = row.keys()
    # SQLite Row resolves ambiguous ASCII names to the first match. Keep
    # named lookup for those layouts and for any missing requested field.
    if len({key.lower() if key.isascii() else key for key in keys}) != len(keys):
        return {}
    return {key: index for index, key in enumerate(keys)}


def _fingerprint_rows(connection, table, columns, output_dir):
    """Stream the two sorted canonical JSON objects for each SQLite row.

    Column classifications and quoted keys are constant within a table.
    Encode simple SQLite scalars directly, delegating path, embedded JSON
    and exceptional values to canonical_cell. Never cache a scientific
    value across rows (in particular, +0.0 and -0.0 compare equal).
    """
    fields = []
    for name in sorted(str(column["name"]) for column in columns):
        prefix = json.encoder.encode_basestring(name) + ":"
        plain = not is_path_column(name) and not _normal_name(name).endswith(_JSON_NAME_SUFFIXES)
        fields.append((name, prefix, is_volatile_column(table, name), plain))

    indexed_fields = None
    for row in _ordered_rows(connection, table, columns):
        if indexed_fields is None:
            positions = _row_positions(connection, row)
            indexed_fields = [(positions.get(name, name), name, prefix, volatile, plain)
                              for name, prefix, volatile, plain in fields]
        full = []
        discrete = []
        for key, name, prefix, volatile, plain in indexed_fields:
            value = row[key]
            if volatile:
                cell = '{"volatile":true}'
            elif value is None:
                cell = "null"
            elif type(value) is int:
                cell = '{"int":"' + str(value) + '"}'
            elif type(value) is float and math.isfinite(value):
                full.append(prefix + '{"float_hex":"' + value.hex() + '"}')
                continue
            elif type(value) is str and plain and not _ABSOLUTE_PATH_RE.match(value):
                cell = '{"text":' + json.encoder.encode_basestring(value) + '}'
            else:
                canonical = canonical_cell(value, table=table, column=name, output_dir=output_dir)
                cell = canonical_json_bytes(canonical).decode("utf-8")
                if isinstance(canonical, dict) and "float_hex" in canonical:
                    full.append(prefix + cell)
                    continue
            field = prefix + cell
            full.append(field)
            discrete.append(field)
        yield row, ("{" + ",".join(full) + "}").encode("utf-8"), ("{" + ",".join(discrete) + "}").encode("utf-8")


def semantic_snapshot(
    connection: sqlite3.Connection,
    *,
    output_dir: Path,
    schema_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a semantic fingerprint and compact numerical checkpoints."""

    schema = _normalize_embedded(dict(schema_payload or {}), output_dir)
    schema_hash = sha256_json(schema)
    tables: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    # A changed disposition, object identity or event cannot pass on the
    # strength of identical numeric moments. Bind every non-real cell and
    # the full scientific schema without copying rows into the receipt.
    discrete = hashlib.sha256(canonical_json_bytes(schema_hash))
    for table in _table_names(connection):
        columns = _table_columns(connection, table)
        descriptors = [dict(column) for column in columns]
        discrete.update(canonical_json_bytes([table, descriptors]))
        row_hasher = hashlib.sha256()
        row_count = 0
        first_row_digest: str | None = None
        last_row_digest: str | None = None
        numeric_accumulators = {
            str(column["name"]): _NumericAccumulator()
            for column in columns
            if not is_volatile_column(table, str(column["name"])) and _numeric_type(str(column.get("type", "")))
        }
        numeric_fields = None
        for raw_row, encoded, discrete_cells in _fingerprint_rows(connection, table, columns, output_dir):
            row_count += 1
            discrete.update(discrete_cells)
            digest = hashlib.sha256(encoded).hexdigest()
            if first_row_digest is None:
                first_row_digest = digest
            last_row_digest = digest
            row_hasher.update(digest.encode("ascii"))
            row_hasher.update(b"\n")
            if numeric_fields is None:
                positions = _row_positions(connection, raw_row)
                numeric_fields = [(positions.get(name, name), accumulator)
                                  for name, accumulator in numeric_accumulators.items()]
            for key, accumulator in numeric_fields:
                accumulator.update(raw_row[key])
        table_record = {
            "name": table,
            "columns": descriptors,
            "volatile_columns": [
                str(column["name"]) for column in columns if is_volatile_column(table, str(column["name"]))
            ],
            "row_count": row_count,
            "rows_sha256": row_hasher.hexdigest(),
            "first_row_sha256": first_row_digest,
            "last_row_sha256": last_row_digest,
        }
        tables.append(table_record)
        checkpoints.append(
            {
                "schema": CHECKPOINT_SCHEMA,
                "metric": "row_count",
                "table": table,
                "value": row_count,
                "kind": "discrete",
            }
        )
        metadata_schema = _indexed_table_schema(schema, table) if numeric_accumulators else {}
        for column in columns:
            name = str(column["name"])
            if name not in numeric_accumulators:
                continue
            summary = numeric_accumulators[name].finish()
            metadata = _schema_column_metadata(metadata_schema, table, name)
            item: dict[str, Any] = {
                "schema": CHECKPOINT_SCHEMA,
                "metric": "numeric_summary",
                "table": table,
                "column": name,
                "unit": metadata.get("unit"),
                "frame": metadata.get("frame"),
                "value": summary,
                "kind": "numeric",
            }
            checkpoints.append(item)
    checkpoints.append(
        {"schema": CHECKPOINT_SCHEMA, "metric": "discrete_identity", "value": discrete.hexdigest(), "kind": "discrete"}
    )
    semantic_body = {
        "schema": SEMANTIC_SCHEMA,
        "schema_sha256": schema_hash,
        "tables": tables,
    }
    semantic_sha = sha256_json(semantic_body)
    checkpoints.sort(key=lambda item: canonical_json_bytes(item))
    return {
        "schema": SEMANTIC_SCHEMA,
        "semantic_sha256": semantic_sha,
        "semantic_hash": semantic_sha,
        "schema_sha256": schema_hash,
        "tables": tables,
        "checkpoints": checkpoints,
        "numerical_checkpoints": checkpoints,
        "checkpoint_policy": {
            "schema": CHECKPOINT_SCHEMA,
            "selection": "numeric columns, row counts, discrete values and schema",
            "absolute_tolerance": DEFAULT_ABSOLUTE_TOLERANCE,
            "relative_tolerance": DEFAULT_RELATIVE_TOLERANCE,
        },
        "schema_payload": schema,
        "schema_payload_sha256": schema_hash,
    }


def parse_canonical_cell(value: Any) -> Any:
    """Decode the small canonical subset needed by the comparison layer."""

    if isinstance(value, Mapping):
        if value.get("volatile") is True:
            return _VOLATILE_SENTINEL
        if "float_hex" in value and len(value) == 1:
            try:
                return float.fromhex(str(value["float_hex"]))
            except (TypeError, ValueError):
                return _UNSUPPORTED_SENTINEL
        if "int" in value and len(value) == 1:
            try:
                return int(str(value["int"]))
            except (TypeError, ValueError):
                return _UNSUPPORTED_SENTINEL
        if "bool" in value and len(value) == 1:
            return bool(value["bool"])
        if "text" in value and len(value) == 1:
            return str(value["text"])
        if "blob_hex" in value and len(value) == 1:
            try:
                return bytes.fromhex(str(value["blob_hex"]))
            except (TypeError, ValueError):
                return _UNSUPPORTED_SENTINEL
        if "json" in value and len(value) == 1:
            return value["json"]
    return value


class _Sentinel:
    pass


_VOLATILE_SENTINEL = _Sentinel()
_UNSUPPORTED_SENTINEL = _Sentinel()


def compare_canonical_values(
    expected: Any,
    actual: Any,
    *,
    absolute_tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
) -> tuple[bool, str | None]:
    """Compare canonical values and explain a tolerated numerical difference."""

    if expected == actual:
        return True, None
    # Decode leaf wrappers before treating a mapping as a nested object.  A
    # float cell is itself represented by ``{"float_hex": ...}``, so handling
    # generic mappings first would compare the hex strings and never apply the
    # declared numerical tolerance.
    expected_leaf = parse_canonical_cell(expected)
    actual_leaf = parse_canonical_cell(actual)
    expected_is_leaf = (
        expected_leaf is not expected
        or isinstance(expected, Mapping)
        and any(key in expected for key in ("volatile", "float_hex", "int", "bool", "text", "blob_hex", "json"))
    )
    actual_is_leaf = (
        actual_leaf is not actual
        or isinstance(actual, Mapping)
        and any(key in actual for key in ("volatile", "float_hex", "int", "bool", "text", "blob_hex", "json"))
    )
    if expected_is_leaf or actual_is_leaf:
        if expected_leaf is _VOLATILE_SENTINEL and actual_leaf is _VOLATILE_SENTINEL:
            return True, None
        if expected_leaf is _UNSUPPORTED_SENTINEL or actual_leaf is _UNSUPPORTED_SENTINEL:
            return False, "unsupported canonical value"
        if (
            isinstance(expected_leaf, (int, float))
            and not isinstance(expected_leaf, bool)
            and isinstance(actual_leaf, (int, float))
            and not isinstance(actual_leaf, bool)
        ):
            difference = abs(float(expected_leaf) - float(actual_leaf))
            limit = max(
                float(absolute_tolerance),
                float(relative_tolerance) * max(abs(float(expected_leaf)), abs(float(actual_leaf))),
            )
            if difference <= limit:
                return True, "numeric value within default tolerance"
        return (expected_leaf == actual_leaf, None if expected_leaf == actual_leaf else "canonical values differ")
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(expected) != set(actual):
            return False, "canonical keys differ"
        tolerated = False
        for key in expected:
            equal, reason = compare_canonical_values(
                expected[key],
                actual[key],
                absolute_tolerance=absolute_tolerance,
                relative_tolerance=relative_tolerance,
            )
            if not equal:
                return False, reason
            tolerated = tolerated or reason is not None
        return True, "numeric value within default tolerance" if tolerated else None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False, "canonical list lengths differ"
        tolerated = False
        for left, right in zip(expected, actual):
            equal, reason = compare_canonical_values(
                left,
                right,
                absolute_tolerance=absolute_tolerance,
                relative_tolerance=relative_tolerance,
            )
            if not equal:
                return False, reason
            tolerated = tolerated or reason is not None
        return True, "numeric value within default tolerance" if tolerated else None
    left = parse_canonical_cell(expected)
    right = parse_canonical_cell(actual)
    if left is _VOLATILE_SENTINEL and right is _VOLATILE_SENTINEL:
        return True, None
    if left is _UNSUPPORTED_SENTINEL or right is _UNSUPPORTED_SENTINEL:
        return False, "unsupported canonical value"
    if (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
    ):
        difference = abs(float(left) - float(right))
        limit = max(float(absolute_tolerance), float(relative_tolerance) * max(abs(float(left)), abs(float(right))))
        if difference <= limit:
            return True, "numeric value within default tolerance"
    return False, "canonical values differ"

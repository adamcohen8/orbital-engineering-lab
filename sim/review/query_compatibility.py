"""Compatibility routing for qualification queries across review schemas."""

from __future__ import annotations

import re
import sqlite3

_SQL_LITERAL = r"(?:''|[^'])*"
_DIAGNOSTIC_FROM = (
    r"FROM\s+fsw_diagnostics\s+AS\s+d\s*,\s*"
    r"json_each\s*\(\s*json_extract\s*\(\s*d\.detail_json\s*,\s*'\$\.fields'\s*\)\s*\)\s+AS\s+field"
)
_DIAGNOSTIC_FILTERS = (
    rf"(?:d\.object_id\s*=\s*'(?P<object_id>{_SQL_LITERAL})'\s+AND\s+)?"
    rf"(?:d\.generated_time_ns\s*>\s*(?P<after_time_ns>[0-9]+)\s+AND\s+)?"
)
_FIELD_NAME = rf"json_extract\s*\(\s*field\.value\s*,\s*'\$\.name'\s*\)\s*=\s*'(?P<field_name>{_SQL_LITERAL})'"
_TEXT_VALUE = rf"json_extract\s*\(\s*field\.value\s*,\s*'\$\.value'\s*\)\s*=\s*'(?P<text_value>{_SQL_LITERAL})'"

_SCALAR_DIAGNOSTIC = re.compile(
    r"\A\s*SELECT\s+CAST\s*\(\s*json_extract\s*\(\s*field\.value\s*,\s*'\$\.value'\s*\)\s+AS\s+REAL\s*\)\s+"
    + _DIAGNOSTIC_FROM
    + rf"\s+WHERE\s+{_DIAGNOSTIC_FILTERS}{_FIELD_NAME}\s+ORDER\s+BY\s+d\.generated_time_ns\s+DESC\s+LIMIT\s+1\s*;?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_COUNT_TEXT = re.compile(
    r"\A\s*SELECT\s+COUNT\s*\(\s*\*\s*\)\s+"
    + _DIAGNOSTIC_FROM
    + rf"\s+WHERE\s+{_DIAGNOSTIC_FILTERS}{_FIELD_NAME}\s+AND\s+{_TEXT_VALUE}\s*;?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_COUNT_INTEGER = re.compile(
    r"\A\s*SELECT\s+COUNT\s*\(\s*\*\s*\)\s+"
    + _DIAGNOSTIC_FROM
    + rf"\s+WHERE\s+{_DIAGNOSTIC_FILTERS}{_FIELD_NAME}\s+AND\s+json_extract\s*\(\s*field\.value\s*,\s*'\$\.value'\s*\)\s*=\s*1\s*;?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_COUNT_POSITIVE_INTEGER = re.compile(
    r"\A\s*SELECT\s+COUNT\s*\(\s*\*\s*\)\s+"
    + _DIAGNOSTIC_FROM
    + rf"\s+WHERE\s+{_DIAGNOSTIC_FILTERS}{_FIELD_NAME}\s+AND\s+CAST\s*\(\s*json_extract\s*\(\s*field\.value\s*,\s*'\$\.value'\s*\)\s+AS\s+INTEGER\s*\)\s*>\s*0\s*;?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_RECEIPT_COUNT = re.compile(
    r"\A\s*SELECT\s+COUNT\s*\(\s*\*\s*\)\s+FROM\s+actuator_command_receipts\s+"
    rf"WHERE\s+json_extract\s*\(\s*detail_json\s*,\s*'\$\.disposition'\s*\)\s*=\s*'(?P<disposition>{_SQL_LITERAL})'\s*;?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name=? LIMIT 1", (table,)
    ).fetchone() is not None


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    quoted = '"' + table.replace('"', '""') + '"'
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({quoted})")}


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _unescape_sql_literal(value: str) -> str:
    return value.replace("''", "'")


def _diagnostic_candidate(query: str) -> tuple[str, re.Match[str]] | None:
    for kind, pattern in (
        ("scalar", _SCALAR_DIAGNOSTIC),
        ("text", _COUNT_TEXT),
        ("integer", _COUNT_INTEGER),
        ("positive_integer", _COUNT_POSITIVE_INTEGER),
    ):
        match = pattern.fullmatch(query)
        if match is not None:
            return kind, match
    return None


def _receipt_candidate(query: str) -> re.Match[str] | None:
    return _RECEIPT_COUNT.fullmatch(query)


def _diagnostic_conditions(match: re.Match[str]) -> list[str]:
    conditions = [f"field.field_name = {_literal(_unescape_sql_literal(match['field_name']))}"]
    if match["object_id"] is not None:
        conditions.append(f"field.object_id = {_literal(_unescape_sql_literal(match['object_id']))}")
    if match["after_time_ns"] is not None:
        conditions.append(f"field.generated_time_ns > {int(match['after_time_ns'])}")
    return conditions


def compatible_review_query(connection: sqlite3.Connection, query: str) -> tuple[str, str]:
    """Prefer normalized fields while retaining read compatibility with v0.9 stores.

    Only the finite legacy query templates used by qualification and maturation
    packets are rewritten. Unrecognized SQL is returned byte-for-byte so its
    complete predicate set remains available to SQLite on the source schema.
    """

    selected = str(query)
    diagnostic = _diagnostic_candidate(selected)
    if diagnostic is not None:
        if not _table_exists(connection, "fsw_diagnostic_fields"):
            return selected, "legacy"
        kind, match = diagnostic
        conditions = _diagnostic_conditions(match)
        if kind == "scalar":
            rewritten = (
                "SELECT COALESCE(field.value_real, CAST(field.value_integer AS REAL), "
                "CAST(field.value_text AS REAL)) FROM fsw_diagnostic_fields AS field "
                f"WHERE {' AND '.join(conditions)} ORDER BY field.generated_time_ns DESC LIMIT 1"
            )
        elif kind == "text":
            conditions.append(f"field.value_text = {_literal(_unescape_sql_literal(match['text_value']))}")
            rewritten = "SELECT COUNT(*) FROM fsw_diagnostic_fields AS field WHERE " + " AND ".join(conditions)
        elif kind == "integer":
            # JSON numeric 1 and true compare equal to 1, but JSON text "1"
            # and real 1.5 do not. Keep the normalized type boundary intact.
            conditions.append("(field.value_integer = 1 OR field.value_real = 1)")
            rewritten = "SELECT COUNT(*) FROM fsw_diagnostic_fields AS field WHERE " + " AND ".join(conditions)
        else:
            conditions.append(
                "COALESCE(field.value_integer, CAST(field.value_real AS INTEGER), "
                "CAST(field.value_text AS INTEGER)) > 0"
            )
            rewritten = "SELECT COUNT(*) FROM fsw_diagnostic_fields AS field WHERE " + " AND ".join(conditions)
        return rewritten, "normalized_diagnostic"

    receipt = _receipt_candidate(selected)
    if receipt is not None:
        # The normalized receipt column is part of the same migration as
        # normalized diagnostic fields. Probe only after the exact template
        # matched, and retain the JSON query for older receipt tables.
        if not _table_exists(connection, "fsw_diagnostic_fields"):
            return selected, "legacy"
        if not _table_exists(connection, "actuator_command_receipts"):
            return selected, "legacy"
        if "disposition" not in _table_columns(connection, "actuator_command_receipts"):
            return selected, "legacy"
        return (
            "SELECT COUNT(*) FROM actuator_command_receipts WHERE disposition = "
            f"{_literal(_unescape_sql_literal(receipt['disposition']))}",
            "normalized_receipt",
        )

    return selected, "legacy"

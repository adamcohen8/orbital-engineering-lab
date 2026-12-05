from __future__ import annotations

import json
import sqlite3

from sim.review.query_compatibility import compatible_review_query


def test_legacy_diagnostic_scalar_query_routes_to_normalized_fields() -> None:
    with sqlite3.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE fsw_diagnostic_fields (object_id TEXT, generated_time_ns INTEGER, "
            "field_name TEXT, value_real REAL, value_integer INTEGER, value_text TEXT)"
        )
        connection.execute(
            "INSERT INTO fsw_diagnostic_fields VALUES ('sat', 10, 'attitude_error_rad', 0.01, NULL, NULL)"
        )
        legacy = (
            "SELECT CAST(json_extract(field.value, '$.value') AS REAL) "
            "FROM fsw_diagnostics AS d, json_each(json_extract(d.detail_json, '$.fields')) AS field "
            "WHERE json_extract(field.value, '$.name') = 'attitude_error_rad' "
            "ORDER BY d.generated_time_ns DESC LIMIT 1"
        )
        query, mode = compatible_review_query(connection, legacy)

        assert mode == "normalized_diagnostic"
        assert connection.execute(query).fetchone() == (0.01,)


def test_legacy_diagnostic_count_preserves_object_time_and_text_predicates() -> None:
    with sqlite3.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE fsw_diagnostic_fields (object_id TEXT, generated_time_ns INTEGER, "
            "field_name TEXT, value_real REAL, value_integer INTEGER, value_text TEXT)"
        )
        connection.executemany(
            "INSERT INTO fsw_diagnostic_fields VALUES (?, ?, ?, NULL, NULL, ?)",
            [("inspector", 4, "executive_phase", "recovery"), ("inspector", 8, "executive_phase", "primary")],
        )
        legacy = (
            "SELECT COUNT(*) FROM fsw_diagnostics AS d, json_each(json_extract(d.detail_json, '$.fields')) AS field "
            "WHERE d.object_id = 'inspector' AND d.generated_time_ns > 5 "
            "AND json_extract(field.value, '$.name') = 'executive_phase' "
            "AND json_extract(field.value, '$.value') = 'primary'"
        )
        query, mode = compatible_review_query(connection, legacy)

        assert mode == "normalized_diagnostic"
        assert connection.execute(query).fetchone() == (1,)


def test_receipt_query_uses_json_for_legacy_store_and_column_for_normalized_store() -> None:
    legacy = (
        "SELECT COUNT(*) FROM actuator_command_receipts "
        "WHERE json_extract(detail_json, '$.disposition') = 'accepted'"
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE actuator_command_receipts (disposition TEXT, detail_json TEXT)")
        connection.execute("INSERT INTO actuator_command_receipts VALUES (NULL, '{\"disposition\":\"accepted\"}')")
        query, mode = compatible_review_query(connection, legacy)
        assert mode == "legacy"
        assert connection.execute(query).fetchone() == (1,)

        connection.execute("CREATE TABLE fsw_diagnostic_fields (field_name TEXT)")
        query, mode = compatible_review_query(connection, legacy)
        assert mode == "normalized_receipt"
        assert connection.execute(query).fetchone() == (0,)


def test_receipt_rewrite_keeps_older_receipt_table_with_normalized_diagnostics() -> None:
    legacy = (
        "SELECT COUNT(*) FROM actuator_command_receipts "
        "WHERE json_extract(detail_json, '$.disposition') = 'accepted'"
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE actuator_command_receipts (detail_json TEXT)")
        connection.execute("INSERT INTO actuator_command_receipts VALUES ('{\"disposition\":\"accepted\"}')")
        connection.execute("CREATE TABLE fsw_diagnostic_fields (field_name TEXT)")

        query, mode = compatible_review_query(connection, legacy)

        assert mode == "legacy"
        assert query == legacy
        assert connection.execute(query).fetchone() == (1,)


def test_diagnostic_rewrite_falls_back_when_an_extra_predicate_would_be_dropped() -> None:
    legacy = (
        "SELECT COUNT(*) FROM fsw_diagnostics AS d, "
        "json_each(json_extract(d.detail_json, '$.fields')) AS field "
        "WHERE d.object_id = 'inspector' "
        "AND json_extract(field.value, '$.name') = 'executive_phase' "
        "AND json_extract(field.value, '$.value') = 'primary' "
        "AND d.topic = 'executive'"
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE fsw_diagnostic_fields (field_name TEXT)")

        query, mode = compatible_review_query(connection, legacy)

        assert mode == "legacy"
        assert query == legacy


def test_receipt_expression_in_an_unrelated_table_is_not_rewritten() -> None:
    unrelated = (
        "SELECT COUNT(*) FROM audit_events "
        "WHERE json_extract(detail_json, '$.disposition') = 'accepted'"
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE fsw_diagnostic_fields (field_name TEXT)")
        connection.execute("CREATE TABLE actuator_command_receipts (disposition TEXT, detail_json TEXT)")
        connection.execute("CREATE TABLE audit_events (detail_json TEXT)")
        connection.execute("INSERT INTO audit_events VALUES ('{\"disposition\":\"accepted\"}')")

        query, mode = compatible_review_query(connection, unrelated)

        assert mode == "legacy"
        assert query == unrelated
        assert connection.execute(query).fetchone() == (1,)


def test_integer_diagnostic_rewrite_preserves_json_numeric_types() -> None:
    values = [True, 1, "1", 1.5]
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE fsw_diagnostics (object_id TEXT, generated_time_ns INTEGER, detail_json TEXT)")
        connection.execute(
            "CREATE TABLE fsw_diagnostic_fields (object_id TEXT, generated_time_ns INTEGER, field_name TEXT, "
            "value_real REAL, value_integer INTEGER, value_text TEXT)"
        )
        for index, value in enumerate(values):
            detail = json.dumps({"fields": [{"name": "pointing_compliant", "value": value}]})
            connection.execute("INSERT INTO fsw_diagnostics VALUES ('sat', ?, ?)", (index, detail))
        connection.executemany(
            "INSERT INTO fsw_diagnostic_fields VALUES ('sat', ?, 'pointing_compliant', ?, ?, ?)",
            [(0, None, 1, None), (1, None, 1, None), (2, None, None, "1"), (3, 1.5, None, None)],
        )
        legacy = (
            "SELECT COUNT(*) FROM fsw_diagnostics AS d, json_each(json_extract(d.detail_json, '$.fields')) AS field "
            "WHERE json_extract(field.value, '$.name') = 'pointing_compliant' "
            "AND json_extract(field.value, '$.value') = 1"
        )
        original = connection.execute(legacy).fetchone()
        query, mode = compatible_review_query(connection, legacy)

        assert mode == "normalized_diagnostic"
        assert original == connection.execute(query).fetchone() == (2,)


def test_scalar_diagnostic_rewrite_preserves_real_and_numeric_text_values() -> None:
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE fsw_diagnostics (object_id TEXT, generated_time_ns INTEGER, detail_json TEXT)")
        connection.execute(
            "CREATE TABLE fsw_diagnostic_fields (object_id TEXT, generated_time_ns INTEGER, field_name TEXT, "
            "value_real REAL, value_integer INTEGER, value_text TEXT)"
        )
        connection.execute(
            "INSERT INTO fsw_diagnostics VALUES ('sat', 10, ?)",
            (json.dumps({"fields": [{"name": "attitude_error_rad", "value": "1.5"}]}),),
        )
        connection.execute(
            "INSERT INTO fsw_diagnostic_fields VALUES ('sat', 10, 'attitude_error_rad', NULL, NULL, '1.5')"
        )
        legacy = (
            "SELECT CAST(json_extract(field.value, '$.value') AS REAL) "
            "FROM fsw_diagnostics AS d, json_each(json_extract(d.detail_json, '$.fields')) AS field "
            "WHERE json_extract(field.value, '$.name') = 'attitude_error_rad' "
            "ORDER BY d.generated_time_ns DESC LIMIT 1"
        )
        original = connection.execute(legacy).fetchone()
        query, mode = compatible_review_query(connection, legacy)

        assert mode == "normalized_diagnostic"
        assert original == connection.execute(query).fetchone() == (1.5,)

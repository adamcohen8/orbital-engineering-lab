from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path

import pytest

from sim.receipts import core, evidence


def _make_store(root: Path, *, output_value: str, scientific_value: float = 42.0, run_id: str = "run-a") -> Path:
    review = root / "review"
    review.mkdir(parents=True)
    db_path = review / "run.sqlite"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE run_metadata (
                run_id TEXT,
                generated_utc TEXT,
                output_dir TEXT,
                config_path TEXT,
                config_json TEXT,
                PRIMARY KEY (run_id)
            );
            CREATE TABLE workflow_artifacts (
                artifact_key TEXT PRIMARY KEY,
                path TEXT,
                size_bytes INTEGER,
                sha256 TEXT
            );
            CREATE TABLE object_state (
                object_id TEXT,
                sample_index INTEGER,
                time_s REAL,
                position_km REAL,
                PRIMARY KEY (object_id, sample_index)
            );
            """
        )
        config = json.dumps(
            {
                "outputs": {"output_dir": output_value},
                "generated_utc": "2026-12-14T00:00:00Z",
                "simulator": {"duration_s": 30.0},
            },
            separators=(",", ":"),
        )
        db.execute(
            "INSERT INTO run_metadata VALUES (?, ?, ?, ?, ?)",
            (run_id, "2026-12-14T00:00:00Z", output_value, "/other/source.yaml", config),
        )
        db.executemany(
            "INSERT INTO workflow_artifacts VALUES (?, ?, ?, ?)",
            [
                ("summary", "summary.json", 12, "a" * 64),
                ("plot", "plot.png", 24, "b" * 64),
            ],
        )
        db.executemany(
            "INSERT INTO object_state VALUES (?, ?, ?, ?)",
            [
                ("chief", 0, 0.0, scientific_value),
                ("chief", 1, 10.0, scientific_value + 1.0),
                ("deputy", 0, 0.0, scientific_value + 2.0),
            ],
        )
    (review / "schema.json").write_text(
        json.dumps(
            {
                "schema_version": "0.17",
                "tables": {"object_state": {"columns": [{"name": "position_km", "unit": "km", "frame": "ECI"}]}},
            }
        ),
        encoding="utf-8",
    )
    return root


def test_reference_without_review_store_is_unverified_and_json_safe(tmp_path: Path) -> None:
    receipt = evidence.reference(tmp_path / "disabled")

    assert receipt["review_sha256"] is None
    assert receipt["status"] == "unverified"
    assert receipt["reason"] == "review_store_missing"
    json.dumps(receipt, sort_keys=True)
    comparison = evidence.compare(receipt, receipt)
    assert comparison["status"] == "unverified"


def test_reference_semantic_identity_ignores_relocation_and_operational_paths(tmp_path: Path) -> None:
    first = _make_store(tmp_path / "producer", output_value=str(tmp_path / "producer"), run_id="producer")
    second = _make_store(tmp_path / "consumer", output_value=str(tmp_path / "consumer"), run_id="consumer")

    expected = evidence.reference(first)
    actual = evidence.reference(second)

    assert expected["status"] == actual["status"] == "available"
    assert expected["review_sha256"] != actual["review_sha256"]
    assert expected["semantic_sha256"] == actual["semantic_sha256"]
    assert any(item["metric"] == "numeric_summary" for item in expected["checkpoints"])
    result = evidence.compare(expected, actual)
    assert result["status"] == "exact", result


def test_small_scientific_difference_is_checkpoint_match_but_not_exact(tmp_path: Path) -> None:
    first = _make_store(tmp_path / "producer", output_value="/one", scientific_value=42.0)
    second = _make_store(tmp_path / "consumer", output_value="/two", scientific_value=42.0 + 5.0e-10)

    result = evidence.compare(evidence.reference(first), evidence.reference(second))

    assert result["status"] == "checkpoints_matched", result
    assert result["details"]["full_local_rows"]["tolerated_numeric_differences"] > 0


def test_scientific_difference_is_mismatch(tmp_path: Path) -> None:
    first = _make_store(tmp_path / "producer", output_value="/one", scientific_value=42.0)
    second = _make_store(tmp_path / "consumer", output_value="/two", scientific_value=43.0)

    result = evidence.compare(evidence.reference(first), evidence.reference(second))

    assert result["status"] == "mismatch"
    assert result["details"]["checkpoints"]["differences"]


def test_changed_checkpoint_policy_fails_closed(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    receipt = evidence.reference(root)
    changed = dict(receipt)
    changed["checkpoint_policy"] = dict(receipt["checkpoint_policy"])
    changed["checkpoint_policy"]["absolute_tolerance"] = 1.0

    result = evidence.compare(receipt, changed)

    assert result["status"] == "mismatch"
    assert any("checkpoint policies differ" in item for item in result["details"]["errors"])


def test_local_store_drift_is_not_silently_accepted(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    receipt = evidence.reference(root)
    with sqlite3.connect(root / "review/run.sqlite") as db:
        db.execute("UPDATE object_state SET position_km = 100.0 WHERE object_id = 'chief' AND sample_index = 0")

    result = evidence.compare(receipt, receipt)

    assert result["status"] == "mismatch"
    assert any("semantic_sha256" in item for item in result["details"]["errors"])


def test_local_schema_drift_is_reported_as_mismatch(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    receipt = evidence.reference(root)
    (root / "review/schema.json").write_text("{not-json", encoding="utf-8")

    result = evidence.compare(receipt, receipt)

    assert result["status"] == "mismatch"
    assert any("could not be fingerprinted" in item for item in result["details"]["errors"])


def test_corrupt_schema_sidecar_is_unverified(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    (root / "review/schema.json").write_text("{not-json", encoding="utf-8")

    receipt = evidence.reference(root)

    assert receipt["status"] == "unverified"
    assert receipt["review_sha256"] is None
    assert receipt["reason"] == "review_store_unavailable"


def test_portable_comparison_refuses_discrete_change_with_same_numeric_moments(tmp_path):
    from sim.receipts.runtime import _portable_reference

    first = _make_store(tmp_path / "producer", output_value="/one")
    second = _make_store(tmp_path / "consumer", output_value="/two")
    with sqlite3.connect(second / "review/run.sqlite") as db:
        db.execute("UPDATE object_state SET object_id='other' WHERE object_id='deputy'")
    expected, actual = (_portable_reference(evidence.reference(path)) for path in [first, second])
    result = evidence.compare(expected, actual)
    assert result["status"] == "mismatch"
    assert result["details"]["checkpoints"]["differences"][0]["key"][0] == "discrete_identity"


def test_portable_comparison_rejects_nonhex_digest_even_when_both_match(tmp_path: Path) -> None:
    from sim.receipts.runtime import _portable_reference

    root = _make_store(tmp_path / "store", output_value="/one")
    portable = _portable_reference(evidence.reference(root))
    portable["review_sha256"] = "z" * 64

    result = evidence.compare(portable, portable)

    assert result["status"] == "mismatch"
    assert "lowercase hexadecimal" in result["details"]["errors"][0]


def test_comparison_rejects_conflicting_identity_aliases(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    expected = evidence.reference(root)
    actual = copy.deepcopy(expected)
    actual["semantic_hash"] = "c" * 64

    result = evidence.compare(expected, actual)

    assert result["status"] == "mismatch"
    assert result["reason"] == "conflicting evidence identity"

    wrapped = {"reference": expected, "semantic_hash": "d" * 64}
    nested_result = evidence.compare(wrapped, expected)
    assert nested_result["status"] == "mismatch"
    assert nested_result["reason"] == "conflicting evidence identity"


def test_comparison_rejects_malformed_checkpoint_entries(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    expected = evidence.reference(root)
    actual = copy.deepcopy(expected)
    actual["checkpoints"].append("not-a-checkpoint")
    actual["numerical_checkpoints"].append("not-a-checkpoint")

    result = evidence.compare(expected, actual)

    assert result["status"] == "mismatch"
    assert any("checkpoint[" in item for item in result["details"]["errors"])

    missing_value = copy.deepcopy(expected)
    for collection in (missing_value["checkpoints"], missing_value["numerical_checkpoints"]):
        collection[0].pop("value", None)
    missing_result = evidence.compare(expected, missing_value)
    assert missing_result["status"] == "mismatch"
    assert any("has no value" in item for item in missing_result["details"]["errors"])


def test_comparison_binds_nested_checkpoint_tolerance_metadata(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    expected = evidence.reference(root)
    actual = copy.deepcopy(expected)
    for collection in (actual["checkpoints"], actual["numerical_checkpoints"]):
        for item in collection:
            if item["metric"] == "numeric_summary":
                item["value"]["tolerance"]["absolute"] = 1.0

    result = evidence.compare(expected, actual)

    assert result["status"] == "mismatch"
    assert result["details"]["checkpoints"]["differences"]


def test_comparison_binds_checkpoint_schema_and_kind_identity(tmp_path: Path) -> None:
    root = _make_store(tmp_path / "store", output_value="/one")
    expected = evidence.reference(root)
    actual = copy.deepcopy(expected)
    for collection in (actual["checkpoints"], actual["numerical_checkpoints"]):
        collection[0]["kind"] = "changed"

    result = evidence.compare(expected, actual)

    assert result["status"] == "mismatch"
    assert result["details"]["checkpoints"]["missing"]


def test_fingerprint_stream_matches_canonical_rows_byte_for_byte(tmp_path: Path) -> None:
    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute(
            'CREATE TABLE samples (seq INTEGER PRIMARY KEY, "z\""Ω", real_value, run_id, '
            'input_path, config_json, nullable, binary_data, "a key")'
        )
        rows = [
            (2, 'line\n"quoted"\t\\', -0.0, "local", r"C:\tmp\x", '{"x":-0.0}', None, b"\x00\xff", 2**63 - 1),
            (1, "é☀", 0.0, 9.5, str(tmp_path / "file"), '{"run_id":7,"y":[true,1.2]}', 1, b"", -2**63),
            (3, "/absolute/file", 1.2e-300, None, "local/path", "bad json", 1.0, None, "λ"),
            (4, 7, "not a float", 10, "a", "null", None, None, "text\x00"),
        ]
        db.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?)", rows)
        columns = hashing._table_columns(db, "samples")
        encoded = list(hashing._fingerprint_rows(db, "samples", columns, tmp_path))
        assert [row["seq"] for row, _, _ in encoded] == [1, 2, 3, 4]
        for raw, full, discrete in encoded:
            expected = hashing.canonical_row(raw, columns, table="samples", output_dir=tmp_path)
            assert full == hashing.canonical_json_bytes(expected)
            assert discrete == hashing.canonical_json_bytes({
                key: value for key, value in expected.items()
                if not (isinstance(value, dict) and "float_hex" in value)
            })
        assert b'"float_hex":"-0x0.0p+0"' in encoded[1][1]
        assert b'"float_hex":"0x0.0p+0"' in encoded[0][1]


@pytest.mark.parametrize("values", [
    [-0.0, 0.0, 0, None], [0, 0.0, -0.0], [4.0, 4, 2, 2.0, "ignored", True, float("inf")],
])
def test_fingerprint_checkpoint_extrema_retain_first_ties(values) -> None:
    from sim.receipts import evidence_hash as hashing

    accumulator = hashing._NumericAccumulator()
    for value in values:
        accumulator.update(value)
    assert hashing.canonical_json_bytes(accumulator.finish()) == hashing.canonical_json_bytes(
        hashing._numeric_summary(values)
    )


def test_fingerprint_uses_query_positions_and_preserves_named_access(tmp_path: Path) -> None:
    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        # table_info excludes generated columns but SELECT * still returns them.
        db.execute(
            'CREATE TABLE samples (seq INTEGER, extra AS (seq * 10), "Ω" REAL, "ω" INTEGER, '
            'run_id INTEGER, payload_json TEXT, raw BLOB)'
        )
        rows = [(1, 2.5, 8, 4, '{"a":-0.0}', b"x"), (2, None, -3, 5, "not json", None)]
        db.executemany("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?)", rows + rows)
        snapshot = hashing.semantic_snapshot(db, output_dir=tmp_path)
        assert snapshot["tables"][0]["row_count"] == 4
        summaries = {item["column"]: item["value"] for item in snapshot["checkpoints"]
                     if item["metric"] == "numeric_summary"}
        assert summaries == {
            "seq": hashing._numeric_summary([1, 1, 2, 2]),
            "Ω": hashing._numeric_summary([2.5, 2.5, None, None]),
            "ω": hashing._numeric_summary([8, 8, -3, -3]),
        }
        # A custom factory must retain the named Row protocol.
        db.row_factory = lambda cursor, row: sqlite3.Row(cursor, row)
        named = hashing.semantic_snapshot(db, output_dir=tmp_path)
        assert hashing.canonical_json_bytes(snapshot) == hashing.canonical_json_bytes(named)


def test_fingerprint_duplicate_field_and_missing_name(tmp_path: Path) -> None:
    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE samples (n INTEGER PRIMARY KEY, speed REAL)")
        db.execute("INSERT INTO samples VALUES (1, 2.0)")
        seq, speed = hashing._table_columns(db, "samples")
        _, full, discrete = next(hashing._fingerprint_rows(db, "samples", [seq, seq, speed], tmp_path))
        assert full.startswith(b'{"n":{"int":"1"},"n":{"int":"1"},"speed":')
        assert discrete == b'{"n":{"int":"1"},"n":{"int":"1"}}'
        with pytest.raises(IndexError, match="No item with that key"):
            next(hashing._fingerprint_rows(db, "samples", [seq, {"name": "missing"}], tmp_path))


def test_local_comparison_rows_match_canonical_cells(tmp_path: Path) -> None:
    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute(
            'CREATE TABLE samples (seq INTEGER PRIMARY KEY, derived AS (seq * 2), run_id, '
            'value, "Ω", "ω", payload_json, file_path, label)'
        )
        db.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)", [
            (1, 17, -0.0, 2**63 - 1, b"bytes", '{"run_id":"id","v":-0.0}', r"hi\there", "value"),
            (2, "id", 0.0, None, "text", "not json", str(tmp_path / "file"), "/absolute"),
        ])
        columns = hashing._table_columns(db, "samples")
        columns.extend([columns[1], {"name": "missing"}, {"name": "VALUE"}])
        normalized = iter(hashing.iter_normalized_rows(db, "samples", columns, output_dir=tmp_path))
        for row in db.execute("SELECT * FROM samples ORDER BY seq"):
            expected = hashing.canonical_row(row, columns, table="samples", output_dir=tmp_path)
            actual = next(normalized)
            assert list(actual) == list(expected)
            assert hashing.canonical_json_bytes(actual) == hashing.canonical_json_bytes(expected)
            actual["run_id"].clear()
            columns.reverse()
        assert next(normalized, None) is None
        db.row_factory = lambda cursor, row: {field[0]: value for field, value in zip(cursor.description, row)}
        custom = list(hashing.iter_normalized_rows(db, "samples", columns, output_dir=tmp_path))
        assert custom == [
            hashing.canonical_row(row, columns, table="samples", output_dir=tmp_path)
            for row in db.execute("SELECT * FROM samples ORDER BY seq")
        ]


def test_local_comparison_rows_reject_nonfinite_in_order(tmp_path: Path) -> None:
    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE samples (seq INTEGER PRIMARY KEY, z REAL, a REAL)")
        db.executemany("INSERT INTO samples VALUES (?,?,?)", [(1, 1.0, 2.0), (2, float("inf"), float("-inf"))])
        columns = hashing._table_columns(db, "samples")
        rows = iter(hashing.iter_normalized_rows(db, "samples", columns, output_dir=tmp_path))
        assert next(rows)["seq"] == {"int": "1"}
        with pytest.raises(hashing.UnsupportedEvidenceValue, match=r"samples\.z"):
            next(rows)


@pytest.mark.parametrize("name", [
    "input_PATH", "d.i-r", "D_ïr", "RÜN_İD", "ﬁle", "μValue", "pathRate", "", "a43", "payload_json",
])
def test_receipt_normalized_names_preserve_ascii_filter(name: str) -> None:
    import re

    from sim.receipts import evidence_hash as hashing

    expected = re.sub(r"[^a-z0-9]", "", name.casefold())
    assert hashing._normal_name(name) == expected
    assert hashing.is_path_column(name) == any(part in expected for part in hashing._PATH_NAME_PARTS)


@pytest.mark.parametrize("columns", [
    [None, {"name": "x", "unit": "first"}, {"name": "x", "unit": "second"}],
    {"x": {"unit": "first"}, "y": "not metadata"},
    [{"name": "x", "unit": "first"}, {"name": 42, "unit": "numeric name"}],
])
def test_receipt_checkpoint_metadata_keeps_first_match_and_signed_schema(tmp_path: Path, columns) -> None:
    from sim.receipts import evidence_hash as hashing

    payload = {
        "columns": {"sample": columns},
        "tables": {"sample": {"columns": [
            {"name": "x", "unit": "ignored"},
            {"name": "y", "frame": "ECI"},
            {"name": "y", "frame": "second"},
        ]}},
    }
    expected_schema = copy.deepcopy(payload)
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute('CREATE TABLE sample (x REAL, y REAL, "42" INTEGER, z INTEGER)')
        db.execute("INSERT INTO sample VALUES (1.25, 2.5, 42, 0)")
        result = hashing.semantic_snapshot(db, output_dir=tmp_path, schema_payload=payload)
        assert payload == expected_schema == result["schema_payload"]
        assert result["schema_sha256"] == hashing.sha256_json(expected_schema)
        by_name = {item["column"]: (item["unit"], item["frame"]) for item in result["checkpoints"]
                   if item["metric"] == "numeric_summary"}
        assert by_name["x"] == ("first", None)
        assert by_name["y"] == (None, "ECI")
        for name in ("x", "y", "42", "z"):
            entry = hashing._schema_column_metadata(expected_schema, "sample", name)
            assert by_name[name] == (entry.get("unit"), entry.get("frame"))
        payload["tables"]["sample"]["columns"][1]["frame"] = "changed"
        refreshed = hashing.semantic_snapshot(db, output_dir=tmp_path, schema_payload=payload)
        assert refreshed["schema_sha256"] != result["schema_sha256"]
        assert next(item for item in refreshed["checkpoints"] if item.get("column") == "y")["frame"] == "changed"


def test_fingerprint_stream_preserves_nonfinite_rejection(tmp_path: Path) -> None:
    import pytest

    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE samples (speed REAL)")
        db.execute("INSERT INTO samples VALUES (?)", (float("inf"),))
        with pytest.raises(hashing.UnsupportedEvidenceValue, match=r"samples\.speed"):
            hashing.semantic_snapshot(db, output_dir=tmp_path)


def _measured_payload(root, *, seed=123, overrides=None):
    from sim.receipts.runtime import _portable_reference

    reference = _portable_reference(evidence.reference(root))
    reference.update(overrides or {})
    study = core.issue({"metadata": {"seed": seed}}, manifest={}, environment={}, reference=reference)
    return {
        "resolved_study": study,
        "receipt_verification": {
            "status": "new",
            "review_status": "available",
            "observed_sha256": reference["review_sha256"],
            "observed_semantic_sha256": reference["semantic_sha256"],
            "receipt_sha256": study["receipt"]["sha256"],
        },
        "truth": [1.0],
    }


def test_scenario_parity_verifies_store_before_separating_custody(tmp_path):
    from sim.performance.suite import _scenario_physics_hash, physics_payload_hash

    a = _make_store(tmp_path / "a", output_value="/one")
    b = _make_store(tmp_path / "b", output_value="/two")
    c = _make_store(tmp_path / "c", output_value="/two", scientific_value=42.00000000000001)
    first, second = _measured_payload(a), _measured_payload(b)
    original = copy.deepcopy(first)
    digest = _scenario_physics_hash(first, a)
    assert _scenario_physics_hash(second, b) == digest
    assert first == original
    assert physics_payload_hash(first) != physics_payload_hash(second)
    assert _scenario_physics_hash(_measured_payload(c), c) != digest
    assert _scenario_physics_hash(_measured_payload(a, seed=124), a) != digest
    assert _scenario_physics_hash(dict(first, truth=[1.0000000000000002]), a) != digest
    with pytest.raises(ValueError, match="review_sha256"):
        _scenario_physics_hash(first, b)
    with pytest.raises(ValueError, match="unavailable"):
        _scenario_physics_hash(first, tmp_path / "missing")


def test_scenario_parity_rejects_forged_or_inconsistent_receipts(tmp_path):
    from sim.performance.suite import _scenario_physics_hash

    root = _make_store(tmp_path / "a", output_value="/one")
    for key, value in (("semantic_sha256", "c" * 64), ("checkpoints", []), ("checkpoint_policy", {})):
        with pytest.raises(ValueError, match=key):
            _scenario_physics_hash(_measured_payload(root, overrides={key: value}), root)
    for key in ("observed_sha256", "observed_semantic_sha256", "receipt_sha256"):
        payload = _measured_payload(root)
        payload["receipt_verification"][key] = "d" * 64
        with pytest.raises(ValueError, match="receipt"):
            _scenario_physics_hash(payload, root)
    payload = _measured_payload(root)
    payload["resolved_study"]["receipt"]["sha256"] = "d" * 64
    payload["receipt_verification"]["receipt_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="integrity"):
        _scenario_physics_hash(payload, root)
    payload = _measured_payload(root)
    payload["resolved_study"]["metadata"]["seed"] += 1
    with pytest.raises(ValueError, match="resolved study"):
        _scenario_physics_hash(payload, root)

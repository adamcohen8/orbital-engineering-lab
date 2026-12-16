from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path

from sim.receipts import evidence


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


def test_fingerprint_stream_preserves_nonfinite_rejection(tmp_path: Path) -> None:
    import pytest

    from sim.receipts import evidence_hash as hashing

    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE samples (speed REAL)")
        db.execute("INSERT INTO samples VALUES (?)", (float("inf"),))
        with pytest.raises(hashing.UnsupportedEvidenceValue, match=r"samples\.speed"):
            hashing.semantic_snapshot(db, output_dir=tmp_path)

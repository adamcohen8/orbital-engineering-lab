from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import jsonschema
import pytest
import yaml

from sim.execution import run_simulation_config_file
from sim.handoff import compare_handoff
from sim.interchange.cli import main as handoff_main
from sim.interchange.comparison import HandoffComparisonError
from sim.interchange.materialization import materialize_onp

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sim" / "interchange" / "examples"
PRODUCT = EXAMPLES / "state_estimate_accepted_current.json"


def _materialize(tmp_path: Path) -> dict:
    return materialize_onp(
        PRODUCT,
        scenario_name="phase8_parity",
        scenario_path=tmp_path / "continuation.yaml",
        output_dir=tmp_path / "run",
        duration_s=2.0,
        dt_s=1.0,
        trust_plugins=True,
    )


def test_handoff_comparison_packet_proves_materialized_and_executed_state_parity(tmp_path: Path) -> None:
    materialized = _materialize(tmp_path)
    packet_path = tmp_path / "materialized_comparison.json"
    packet = compare_handoff(
        PRODUCT,
        materialized["scenario_path"],
        output_path=packet_path,
    )

    assert packet["status"] == "equivalent"
    assert packet["summary"]["failed_count"] == 0
    assert packet["execution_evidence"] == {"status": "not_supplied", "execution_occurred": False}
    assert packet_path.is_file()
    assert packet["materialization"]["execution_occurred"] is False

    run_simulation_config_file(materialized["scenario_path"])
    executed = compare_handoff(
        PRODUCT,
        materialized["scenario_path"],
        run_output_dir=tmp_path / "run",
        output_path=tmp_path / "executed_comparison.json",
    )
    assert executed["status"] == "equivalent"
    assert executed["execution_evidence"]["status"] == "compared"
    assert executed["execution_evidence"]["execution_occurred"] is True
    assert any(item["check_id"] == "execution.initial_absolute_state" for item in executed["checks"])

    schema = json.loads(
        (ROOT / "sim" / "interchange" / "schemas" / "oel-handoff-comparison-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(executed, schema)


def test_handoff_comparison_fails_on_semantic_drift(tmp_path: Path) -> None:
    materialized = _materialize(tmp_path)
    scenario_path = Path(materialized["scenario_path"])
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    scenario["objects"]["example_satellite"]["initial_state"]["position_eci_km"][0] += 1.0
    scenario_path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")

    packet = compare_handoff(PRODUCT, scenario_path)

    assert packet["status"] == "failed"
    assert {"manifest.scenario_digest", "state.position_eci_km"}.issubset(
        set(packet["summary"]["failed_check_ids"])
    )


def test_comparison_cannot_replace_its_own_inputs(tmp_path: Path) -> None:
    materialized = _materialize(tmp_path)
    scenario_path = Path(materialized["scenario_path"])
    before = scenario_path.read_bytes()
    with pytest.raises(HandoffComparisonError, match="distinct"):
        compare_handoff(PRODUCT, scenario_path, output_path=scenario_path)
    assert scenario_path.read_bytes() == before


@pytest.mark.parametrize("mutation", [
    "UPDATE object_state SET time_s = 0.5 WHERE sample_index = 0",
    "UPDATE object_state SET sample_index = 7 WHERE sample_index = 0",
    "INSERT INTO object_state SELECT * FROM object_state WHERE sample_index = 0",
    "UPDATE object_state_frame SET state_frame = 'TEME'",
])
def test_execution_comparison_requires_unique_initial_eci_sample(tmp_path: Path, mutation: str) -> None:
    materialized = _materialize(tmp_path)
    run_simulation_config_file(materialized["scenario_path"])
    with sqlite3.connect(tmp_path / "run/review/run.sqlite") as db:
        db.execute(mutation)
    packet = compare_handoff(PRODUCT, materialized["scenario_path"], run_output_dir=tmp_path / "run")
    assert packet["status"] == "failed"
    assert "execution.initial_absolute_state" in packet["summary"]["failed_check_ids"]


def test_execution_comparison_rejects_review_store_from_another_config(tmp_path: Path) -> None:
    materialized = _materialize(tmp_path)
    run_simulation_config_file(materialized["scenario_path"])
    db = tmp_path / "run" / "review" / "run.sqlite"
    with sqlite3.connect(db) as connection:
        raw = connection.execute("SELECT config_json FROM run_metadata").fetchone()[0]
        config = json.loads(raw)
        config["scenario_name"] = "unrelated_run_with_same_initial_state"
        changed = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        changed_hash = hashlib.sha256(changed.encode("utf-8")).hexdigest()
        connection.execute(
            "UPDATE run_metadata SET scenario_name = ?, config_json = ?, config_sha256 = ?",
            (config["scenario_name"], changed, changed_hash),
        )
        connection.commit()

    packet = compare_handoff(
        PRODUCT,
        materialized["scenario_path"],
        run_output_dir=tmp_path / "run",
    )

    assert packet["status"] == "failed"
    assert "execution.config_sha256" in packet["summary"]["failed_check_ids"]


def test_compare_handoff_cli_writes_packet_and_never_executes(tmp_path: Path, capsys) -> None:
    materialized = _materialize(tmp_path)
    packet_path = tmp_path / "cli_comparison.json"
    code = handoff_main(
        [
            "compare-handoff",
            "--product",
            str(PRODUCT),
            "--scenario",
            materialized["scenario_path"],
            "--output",
            str(packet_path),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "equivalent"
    assert payload["execution_evidence"]["execution_occurred"] is False
    assert packet_path.is_file()
    assert (tmp_path / "run").exists() is False


def test_phase8_schema_and_facade_are_public_and_closed() -> None:
    schema = json.loads(
        (ROOT / "sim" / "interchange" / "schemas" / "oel-handoff-comparison-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["schema_id"]["const"] == "oel-handoff-comparison-v1"
    assert schema["additionalProperties"] is False
    assert schema["properties"]["checks"]["items"]["additionalProperties"] is False

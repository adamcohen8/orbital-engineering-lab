"""Exercise the explicit graph executor against real domain owners."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from sim.analysis.history_adapters import AnalysisHistory
from sim.study import (
    StudyLifecycleError,
    execute_study,
    main,
    preflight_study_execution,
    recompute_study_execution,
    study_execution_catalog,
    verify_study_bundle,
    verify_study_execution,
)
from sim.tests.test_schedule_power_study import EPOCH_JD_UTC
from sim.tests.test_schedule_power_study import inputs as inputs
from sim.tests.test_study_lifecycle import _claims, _lifecycle_schema, _plan, _request
from sim.trajectory import TrajectoryEvent, trajectory_history_to_mapping

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
PROBLEMS = {
    "mission_scheduling": "mission_scheduling/public_two_asset_collection_problem.json",
    "orbit_lifetime": "orbit_lifetime/public_low_orbit_decay_problem.json",
    "trajectory_targeting": "trajectory_targeting/hohmann_apoapsis.json",
    "conjunction_assessment": "conjunction/synthetic_crossing.json",
    "constellation_design": "constellation_design/public_walker_ground_network_trade.json",
}


def _execution(capabilities):
    return {
        "schema_version": "oel.local_study_execution.v1",
        "request": _request(capabilities),
        "plan": _plan(capabilities),
        "claims": _claims(capabilities),
        "inputs": {
            key.replace("_", "-"): {"problem": json.loads((EXAMPLES / PROBLEMS[key]).read_text())}
            for key in capabilities if key in PROBLEMS
        },
    }


def _coupled(inputs):
    _, problem, history = inputs
    doc = _execution(("mission_scheduling", "spacecraft_power"))
    step = doc["plan"]["steps"][0]
    assert step["step_id"] == "spacecraft-power"
    step["depends_on"] = ["mission-scheduling"]
    doc["inputs"]["spacecraft-power"] = {
        "problem": problem,
        "history": history,
        "activity_power_w": {"observation": 180.0, "downlink": 120.0},
        "schedule_epoch_jd_utc": EPOCH_JD_UTC,
    }
    return doc


def test_execution_catalog_all_solvers_and_identity(tmp_path):
    doc = _execution(tuple(PROBLEMS))
    assert set(study_execution_catalog()) == {
        *PROBLEMS,
        "spacecraft_power",
        "scheduled_resources",
        "aero_pass",
        "aero_comparison",
    }
    report = preflight_study_execution(doc)
    output = tmp_path / "combined"
    receipt = execute_study(doc, output, expected_sha256=report["execution_sha256"])["receipt"]
    assert set(receipt["order"]) == set(doc["inputs"])
    assert (output / "execution.json").is_file()
    assert verify_study_bundle(output / "study")["bundle_semantic_sha256"] == receipt["bundle_semantic_sha256"]
    with pytest.raises(StudyLifecycleError, match="new directory"):
        execute_study(doc, output, expected_sha256=report["execution_sha256"])


def test_power_consumes_verified_schedule_and_can_be_reexecuted(tmp_path, inputs, capsys):
    doc = _coupled(inputs)
    doc["claims"]["claims"][0]["assertions"] = [{
        "assertion_id": "check-completed",
        "evidence": {"step_id": "spacecraft-power", "json_pointer": "/status"},
        "operator": "equals",
        "expected": "completed",
    }]
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(doc))
    assert main(["check-execution", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["order"] == ["mission-scheduling", "spacecraft-power"]
    for command, name in (("execute", "first"), ("recompute", "second")):
        output = tmp_path / name
        assert main([command, str(path), "--expected-sha256", report["execution_sha256"],
                     "--output-dir", str(output)]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["study"]["assertion_status_counts"]["passed"] == 1
        if command == "recompute":
            assert result["comparison"]["status"] == "equivalent"
        assert main(["verify-execution", str(output)]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "verified"
        path = output
    assert (tmp_path / "first/receipt.json").read_bytes() == (tmp_path / "second/receipt.json").read_bytes()
    schedule = json.loads((output / "study/evidence/mission-scheduling.json").read_text())
    power = json.loads((output / "study/evidence/spacecraft-power.json").read_text())
    assert schedule["schedule_semantic_sha256"] in power["source_product_sha256s"]


def _scheduled_resources_execution():
    """Exercise the real graph route, including its retained history contract."""

    history = AnalysisHistory(
        object_id="SAT-A",
        product_kind="synthetic_scheduled_resources_history",
        state_provider_id="test:scheduled-resources",
        frame="eci",
        initial_jd_utc=EPOCH_JD_UTC,
        times_s=np.array([0.0, 60.0, 120.0]),
        position_eci_km=np.array([[7000.0, 0.0, 0.0], [7000.0, 450.0, 0.0], [7000.0, 900.0, 0.0]]),
        velocity_eci_km_s=np.array([[0.0, 7.5, 0.0], [0.001, 7.5, 0.0], [0.001, 7.5, 0.0]]),
        attitude_quat_bn=np.array([[1.0, 0.0, 0.0, 0.0]] * 3),
        attitude_source_kind="analytic_ideal",
        attitude_provider_id="test:identity",
        events=(TrajectoryEvent(
            event_id="test-burn",
            object_id="SAT-A",
            sample_index=1,
            time_s=60.0,
            kind="impulsive_maneuver",
            frame="eci",
            pre_state_eci=(7000.0, 450.0, 0.0, 0.0, 7.5, 0.0),
            post_state_eci=(7000.0, 450.0, 0.0, 0.001, 7.5, 0.0),
            delta_v_eci_m_s=(1.0, 0.0, 0.0),
        ),),
    )
    resource_specs = {
        "numeric_backend": "python",
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 2.0, "normal_body": [1.0, 0.0, 0.0], "efficiency": 0.3}],
            "baseline_load_w": 0.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": 0.5,
            "max_charge_w": 1000.0,
            "max_discharge_w": 1000.0,
        },
        "thermal": {
            "enabled": True,
            "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 10_000.0,
            "solar_absorptivity": 0.0,
            "infrared_emissivity": 0.8,
            "projected_area_m2": 1.0,
            "radiating_area_m2": 4.0,
            "internal_heat_w": 0.0,
        },
    }
    document = _execution(("mission_scheduling", "scheduled_resources"))
    document["plan"]["steps"][0]["depends_on"] = ["mission-scheduling"]
    # Exercise the typed handoff of the parent asset's initial storage and
    # horizon delivery policy; the consumer does not silently default these
    # values independently of the schedule producer.
    document["inputs"]["mission-scheduling"]["problem"]["assets"][0]["initial_storage_bytes"] = 25.0
    document["inputs"]["mission-scheduling"]["problem"]["opportunities"][1]["downlink_capacity_bytes"] = 125.0
    document["inputs"]["scheduled-resources"] = {
        "problem": {
            "epoch_jd_utc": EPOCH_JD_UTC,
            "history": trajectory_history_to_mapping(history),
            "resource_specs": resource_specs,
            "activity_power_w": {"observation": 10.0, "downlink": 5.0},
            "asset_id": "SAT-A",
        },
    }

    return document


def test_scheduled_resources_preflight_rejects_other_asset_deadline():
    document = _scheduled_resources_execution()
    problem = document["inputs"]["scheduled-resources"]["problem"]
    problem["delivery_deadlines_s"] = {"B-OBS-1": 80.0}
    with pytest.raises(StudyLifecycleError, match="different asset"):
        preflight_study_execution(document)
    problem["delivery_deadlines_s"] = {"A-OBS-1": 80.0}
    assert preflight_study_execution(document)["status"] == "valid"


def test_scheduled_resources_registered_route_executes_and_verifies(tmp_path):
    document = _scheduled_resources_execution()
    report = preflight_study_execution(document)
    assert report["order"] == ["mission-scheduling", "scheduled-resources"]
    output = tmp_path / "scheduled-resources-route"
    result = execute_study(document, output, expected_sha256=report["execution_sha256"])
    assert result["status"] == "completed"
    verified = verify_study_execution(output)
    assert verified["status"] == "verified"

    schedule = json.loads((output / "study/evidence/mission-scheduling.json").read_text())
    evidence = json.loads((output / "study/evidence/scheduled-resources.json").read_text())
    assert evidence["schema_version"] == "oel.scheduled_resources_evidence.v1"
    assert evidence["source_product_sha256s"] == [schedule["schedule_semantic_sha256"]]
    assert evidence["activity_count"] == len(evidence["activities"])
    assert evidence["resource_summary"]["served_energy_wh"] <= evidence["resource_summary"]["requested_energy_wh"]
    assert evidence["default_delivery_deadline_s"] == 120.0
    assert evidence["resource_summary"]["initial_storage_bytes"] == 25.0

    resources_path = output / "products" / "scheduled-resources" / "resources"
    assert resources_path.is_dir()
    from sim.review.scheduled_resources import materialize_resource_review

    review = materialize_resource_review(resources_path, tmp_path / "resource-review")
    assert Path(review["review_db"]).is_file()
    assert review["result_semantic_sha256"] == evidence["result_semantic_sha256"]
    history_path = resources_path / "scheduled_resources_history.json"
    history_path.write_text(history_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(StudyLifecycleError, match="product|receipt|artifact|history"):
        verify_study_execution(output)


def test_scheduled_resources_route_recomputes_and_detects_dependency_tampering(tmp_path):
    document = _execution(("mission_scheduling", "scheduled_resources"))
    document["plan"]["steps"][0]["depends_on"] = ["mission-scheduling"]
    history = AnalysisHistory(
        object_id="SAT-A",
        product_kind="synthetic_scheduled_resources_history",
        state_provider_id="test:scheduled-resources-recompute",
        frame="eci",
        initial_jd_utc=EPOCH_JD_UTC,
        times_s=np.array([0.0, 60.0, 120.0]),
        position_eci_km=np.array([[7000.0, 0.0, 0.0], [7000.0, 450.0, 0.0], [7000.0, 900.0, 0.0]]),
        velocity_eci_km_s=np.array([[0.0, 7.5, 0.0]] * 3),
        attitude_quat_bn=np.array([[1.0, 0.0, 0.0, 0.0]] * 3),
        attitude_source_kind="analytic_ideal",
        attitude_provider_id="test:identity",
    )
    document["inputs"]["scheduled-resources"] = {
        "problem": {
            "epoch_jd_utc": EPOCH_JD_UTC,
            "history": trajectory_history_to_mapping(history),
            "resource_specs": {
                "numeric_backend": "python",
                "power": {
                    "enabled": True,
                    "panels": [{"area_m2": 2.0, "normal_body": [1.0, 0.0, 0.0], "efficiency": 0.3}],
                    "baseline_load_w": 0.0,
                    "battery_capacity_wh": 100.0,
                    "initial_soc": 0.5,
                    "max_charge_w": 1000.0,
                    "max_discharge_w": 1000.0,
                },
                "thermal": {
                    "enabled": True,
                    "initial_temperature_k": 290.0,
                    "heat_capacity_j_k": 10_000.0,
                    "solar_absorptivity": 0.0,
                    "infrared_emissivity": 0.8,
                    "projected_area_m2": 1.0,
                    "radiating_area_m2": 4.0,
                    "internal_heat_w": 0.0,
                },
            },
            "activity_power_w": {"observation": 10.0, "downlink": 5.0},
            "asset_id": "SAT-A",
        },
    }
    report = preflight_study_execution(document)
    output = tmp_path / "original"
    execute_study(document, output, expected_sha256=report["execution_sha256"])
    replay = recompute_study_execution(
        output, tmp_path / "recomputed", expected_sha256=report["execution_sha256"]
    )
    assert replay["comparison"]["status"] == "equivalent"
    assert replay["receipt"]["product_receipts"] == json.loads(
        (output / "receipt.json").read_text(encoding="utf-8")
    )["product_receipts"]

    evidence_path = output / "study/evidence/scheduled-resources.json"
    evidence = json.loads(evidence_path.read_text())
    evidence["source_product_sha256s"] = ["0" * 64]
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(StudyLifecycleError, match="receipt|bundle|digest|semantic|bind|retained"):
        verify_study_execution(output)


def test_invalid_graph_or_changed_inputs_never_run_a_solver(tmp_path, inputs, monkeypatch):
    from sim.analysis import mission_scheduling

    monkeypatch.setattr(mission_scheduling, "solve_mission_schedule", lambda *_: pytest.fail("executed during check"))
    doc = _coupled(inputs)
    report = preflight_study_execution(doc)
    consumer = doc["inputs"]["spacecraft-power"]
    consumer["activity_power_w"]["observation"] += 1
    output = tmp_path / "no-output"
    with pytest.raises(StudyLifecycleError, match="digest mismatch"):
        execute_study(doc, output, expected_sha256=report["execution_sha256"])
    consumer["schedule_epoch_jd_utc"] += 1
    with pytest.raises(StudyLifecycleError, match="epoch"):
        preflight_study_execution(doc)
    assert not output.exists()


def test_reject_foreign_inputs_and_duplicate_json(tmp_path, capsys):
    doc = _execution(("mission_scheduling",))
    doc["inputs"]["mission-scheduling"]["command"] = "other"
    with pytest.raises(StudyLifecycleError, match="standalone inputs"):
        preflight_study_execution(doc)
    path = tmp_path / "ambiguous.json"
    path.write_text('{"inputs": {}, "inputs": {}}')
    assert main(["check-execution", str(path)]) == 2
    assert "Duplicate JSON" in capsys.readouterr().out


def test_verify_checks_receipt_without_native_execution(tmp_path, monkeypatch):
    from sim.analysis import study_execution

    doc = _execution(("mission_scheduling",))
    output = tmp_path / "study"
    report = preflight_study_execution(doc)
    execute_study(doc, output, expected_sha256=report["execution_sha256"])
    monkeypatch.setattr(study_execution, "_check_backend", lambda *_: pytest.fail("native preflight"))
    assert verify_study_execution(output)["status"] == "verified"
    receipt = json.loads((output / "receipt.json").read_text())
    receipt["order"] = []
    (output / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(StudyLifecycleError, match="receipt"):
        verify_study_execution(output)
    doc["request"]["title"] = "Different study"
    (output / "execution.json").write_text(json.dumps(doc))
    with pytest.raises(StudyLifecycleError, match="request"):
        verify_study_execution(output)


def test_public_example_integrity_is_separate_from_assertion_outcome(tmp_path):
    doc = json.loads((EXAMPLES / "mission_scheduling/public_schedule_execution.json").read_text())
    validator = Draft202012Validator(_lifecycle_schema())
    for record in ("request", "plan", "claims"):
        validator.validate(doc[record])
    assert study_execution_catalog()["mission_scheduling"]["contract_version"].endswith(".v1")
    for expected, disposition in [(2, "passed"), (1000, "failed")]:
        doc["claims"]["claims"][0]["assertions"][0]["expected"] = expected
        check = preflight_study_execution(doc)
        execute_study(doc, tmp_path / disposition, expected_sha256=check["execution_sha256"])
        study = verify_study_execution(tmp_path / disposition)["study"]
        assert study["status"] == "verified"
        assert study["assertion_status_counts"][disposition] == 1

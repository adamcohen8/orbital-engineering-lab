"""J1--J5 integrated ORBINT teaching-fixture checks."""

from __future__ import annotations

import copy

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.integrated_investigations import (
    PACKET_SCHEMA,
    RUN_SCHEMA,
    STUDY_IDS,
    list_studies,
    prepare,
    replay,
    run,
    submit_blind,
    unlock_blind,
    verify,
)


def _history(packet):
    body = packet["data"]
    history = body["history"]["data"]
    assert history["schema"] == "oel.orbint.integrated_history.v1"
    assert all(row["time_s"] <= history["cutoff_s"] for row in history["rows"])
    return history


def _complete_submission():
    return {
        "baseline": {"hypothesis": "passive_drift", "prediction": "continued drift"},
        "competing_hypothesis": {"hypothesis": "altitude", "prediction": "repeatable corrections"},
        "falsification": {"test": "withheld correction cycle", "result": "predeclared"},
        "prediction": {"hypothesis": "altitude", "horizon": "one confirmation cycle"},
        "uncertainty": {"statement": "conditional on the tested policy set"},
        "preferred_hypothesis": "altitude",
    }


def test_catalog_declares_five_open_development_studies() -> None:
    catalog = list_studies()
    assert catalog["schema"] == "oel.orbint.integrated_investigations.v1"
    assert [row["id"] for row in catalog["studies"]] == list(STUDY_IDS)
    assert all(row["development_status"] == "public_teaching_fixture" for row in catalog["studies"])
    assert all(row["archival_or_operational_claim"] is False for row in catalog["studies"])


@pytest.mark.parametrize("study_id", STUDY_IDS)
def test_packets_are_as_of_and_portably_replayable(study_id: str) -> None:
    packet = prepare(study_id, seed=170)
    assert packet["data"]["schema"] == PACKET_SCHEMA
    assert packet["data"]["status"] == "issued"
    assert packet["data"]["evaluator_boundary"]["confirmation_rows"] == "not included"
    _history(packet)
    replayed = replay(packet)
    assert replayed["verified"] is True
    assert replayed["packet_sha256"] == packet["sha256"]


def test_j1_preserves_effective_parameter_ambiguity_and_independent_check() -> None:
    result = run("J1_unknown_spacecraft", seed=170)
    assessment = result["assessment"]["data"]
    assert assessment["outcome"] == "ambiguous_effective_parameters"
    assert assessment["intent_established"] is False
    assert assessment["negative_control"]["status"] == "passed"
    assert any(item["check"].startswith("independent PropertyArc") for item in assessment["independent_outcomes"])
    assert all(item["status"] == "withheld" for item in assessment["estimates_and_limits"])
    assert verify(result)["verified"] is True
    assert replay(result)["verified"] is True


def test_j2_runs_separate_selection_and_confirmation_and_keeps_equivalent_control_ambiguous() -> None:
    result = run("J2_stationkeeping", seed=170, controls=True)
    assessment = result["assessment"]["data"]
    assert assessment["outcome"] == "confirmed_within_model_set"
    assert (
        assessment["coverage_summary"]["selection_cutoff_s"] < assessment["coverage_summary"]["confirmation_cutoff_s"]
    )
    assert assessment["negative_control"]["case"] == "equivalent"
    assert assessment["negative_control"]["passed"] is True
    assert assessment["independent_outcomes"][0]["status"] == "complete"
    assert assessment["independent_outcomes"][1]["status"] == "not_executed"
    source = result["packet"]["data"]["source_receipt"]
    assert source["sha256"] != source["companion_sha256"]
    assert replay(result)["verified"] is True


def test_j3_matches_environmental_change_and_impulse_controls() -> None:
    result = run("J3_atmospheric_anomaly", seed=170, controls=True)
    assessment = result["assessment"]["data"]
    assert assessment["outcome"] == "drag"
    assert assessment["negative_control"]["density_outcome"] == "drag"
    assert assessment["negative_control"]["impulse_outcome"] == "change"
    assert assessment["negative_control"]["passed"] is True
    assert "effective product" in assessment["independent_outcomes"][1]["conclusion"]
    assert replay(result)["verified"] is True


def test_j3_preserves_declared_search_mode_and_seed() -> None:
    result = run("J3_atmospheric_anomaly", mode="brute_force", seed=271)
    assert result["packet"]["data"]["mode"] == "brute_force"
    assert result["packet"]["data"]["seed"] == 271
    assessment = result["assessment"]["data"]
    assert assessment["search_method"] == "brute_force"
    assert assessment["coverage_summary"]["fixture_seed"] == 271
    assert assessment["negative_control"]["status"] == "complete"


def test_j4_replays_history_but_does_not_pass_the_archival_gate() -> None:
    result = run("J4_historical_science_mission", seed=170)
    packet = result["packet"]
    assessment = result["assessment"]["data"]
    assert assessment["status"] == "unavailable"
    assert assessment["outcome"] == "unavailable_archival_gate"
    assert packet["data"]["analyst_view"]["plan"]["archival_gate"] == "unavailable"
    assert packet["data"]["analyst_view"]["plan"]["real_world_claim"] is False
    assert assessment["independent_outcomes"][0]["status"] == "complete"
    assert replay(result)["verified"] is True


def test_j5_requires_a_receipt_bound_complete_submission_before_unlock() -> None:
    packet = prepare("J5_blind_ai", seed=170)
    incomplete = submit_blind(packet, {"baseline": {"hypothesis": "passive_drift"}})
    locked = unlock_blind(packet, incomplete)
    assert incomplete["data"]["status"] == "insufficient_inputs"
    assert locked["data"]["future_evidence"] == "locked"
    assert locked["data"]["minimal_request"]
    altered = copy.deepcopy(incomplete)
    altered["data"]["status"] = "submitted"
    altered["sha256"] = canonical_digest(altered["data"])
    with pytest.raises(ValueError, match="disagree"):
        unlock_blind(packet, altered)

    with pytest.raises(ValueError, match="may not be null"):
        submit_blind(packet, {**_complete_submission(), "prediction": None})

    submission = submit_blind(packet, _complete_submission())
    unlocked = unlock_blind(packet, submission)
    assert submission["data"]["status"] == "submitted"
    assert unlocked["data"]["future_evidence"] == "unlocked_after_receipt"
    assert unlocked["data"]["public_teaching_fixture"] is True
    assert unlocked["data"]["not_a_live_blind_score"] is True

    altered = copy.deepcopy(packet)
    altered["data"]["seed"] = 171
    with pytest.raises(ValueError, match="digest"):
        unlock_blind(altered, submission)


def test_j5_run_is_replayable_and_clearly_not_a_live_blind_score() -> None:
    result = run("J5_blind_ai", seed=170)
    assert result["schema"] == RUN_SCHEMA
    assessment = result["assessment"]["data"]
    assert assessment["public_teaching_fixture"] is True
    assert assessment["not_a_live_blind_score"] is True
    assert assessment["independent_outcomes"][0]["status"] == "not_executed"
    assert verify(result)["verified"] is True
    assert replay(result)["verified"] is True


def test_verify_rejects_a_resealed_packet_from_another_study() -> None:
    result = run("J1_unknown_spacecraft", seed=170)
    forged = copy.deepcopy(result)
    forged_packet = copy.deepcopy(forged["packet"])
    forged_packet["data"]["study_id"] = "J4_historical_science_mission"
    forged_packet["sha256"] = canonical_digest(forged_packet["data"])
    forged["packet"] = forged_packet
    forged["run_sha256"] = canonical_digest({key: value for key, value in forged.items() if key != "run_sha256"})
    with pytest.raises(ValueError, match="study"):
        verify(forged)


def test_replay_rejects_changed_outcome_and_rebuilds_fixture(monkeypatch):
    from sim.orbint import integrated_investigations as owner

    result = run("J4_historical_science_mission")
    changed = copy.deepcopy(result)
    changed["assessment"]["data"]["outcome"] = "tampered"
    with pytest.raises(ValueError, match="digest"):
        replay(changed)

    def unavailable(*args):
        raise ValueError("missing fixture")

    monkeypatch.setattr(owner, "_j4_fixture", unavailable)
    with pytest.raises(ValueError, match="missing fixture"):
        replay(result)


def test_cli_does_not_coerce_control_strings():
    from sim.orbint.interface import execute

    result = execute("run_integrated_investigation", inputs={"study_id": "J1_unknown_spacecraft", "controls": "false"})
    assert not result["ok"] and "boolean" in result["error"]

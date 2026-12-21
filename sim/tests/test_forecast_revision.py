"""As-issued claims, future-data isolation, corrections and rolling evaluation."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.__main__ import main
from sim.orbint.comparison_contract import observation_packet
from sim.orbint.delivery import _seal
from sim.orbint.forecast import (
    assess_forecast,
    correct_forecast,
    forecast_delivery,
    issue_forecast,
    revise_forecast,
    verify_forecast,
)


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[2] / "examples/tracking_od/forecast_revision.py"
    return runpy.run_path(str(path))["generate"]()


def _delivery(study, values, *, offset=0, supersedes=None):
    issue = study["issued"]["data"]
    plan = issue["comparison"]["data"]["plan"]
    observed = observation_packet(plan["arc_id"], plan["rows"], values)
    return forecast_delivery(
        observed,
        observations_sha256=observed["sha256"],
        delivered_s=issue["plan"]["horizons"][-1]["end_s"] + offset,
        supersedes=supersedes,
    )


def _assess(study, delivery):
    return assess_forecast(
        study["issued"], delivery, expected_sha256=study["issued"]["sha256"], delivery_sha256=delivery["sha256"]
    )


def test_forecasts_are_scored_before_revision(study):
    old = study["issued"]["data"]
    outcome = study["assessment"]["data"]
    new = study["child"]["data"]
    assert old["selection_result"]["data"]["preferred"] == old["claim"]["model"]
    assert outcome["status"] == "contradicted"
    assert outcome["contrary"]["claim_minus_rival_nats"] < 0
    assert len(outcome["result"]["data"]["scores"]) == len(old["comparison"]["data"]["candidates"])
    assert new["parent"]["withdrawals"] == [old["claim"]["id"]]
    assert new["parent"]["assessment_sha256"] == study["assessment"]["sha256"]
    assert new["parent"]["contrary"] == outcome["contrary"]
    assert new["plan"]["horizons"][0]["start_s"] > old["plan"]["horizons"][-1]["end_s"]
    assert study["fresh"]["data"]["status"] == "confirmed_within_model_set"
    for name, assessment in (("issued", "assessment"), ("child", "fresh")):
        assert verify_forecast(
            study[name],
            study[assessment],
            expected_sha256=study[name]["sha256"],
            assessment_sha256=study[assessment]["sha256"],
        )["verified"]
        assert not study[assessment]["data"]["intent_established"]


def test_missing_delivery_preserves_horizon_visibility(study):
    values = study["assessment"]["data"]["delivery"]["data"]["observations"]["data"]["values"]
    ids = study["issued"]["data"]["plan"]["horizons"][0]["row_ids"]
    partial = _assess(study, _delivery(study, {k: v for k, v in values.items() if k in ids}))["data"]
    assert partial["status"] == "not_ready"
    assert partial["horizons"][0]["coverage"]["complete"]
    assert not partial["horizons"][1]["coverage"]["complete"]
    assert partial["events"][1]["observed"] is None
    assert all(c["event_time_error_s"] is None for c in partial["events"][1]["candidates"])
    assert _assess(study, _delivery(study, {}))["data"]["status"] == "not_ready"
    with pytest.raises(ValueError, match="close"):
        _assess(study, _delivery(study, values, offset=-1))


def test_late_correction_keeps_the_original_issue_and_decision(study):
    issued = study["issued"]
    packet = issued["data"]["comparison"]["data"]
    model = next(c for c in packet["candidates"] if c["id"] == issued["data"]["claim"]["model"])
    rows = [r for r in packet["plan"]["rows"] if r["mask"]]
    values = {r["row_id"]: v for r, v in zip(rows, model["attempts"][0]["prediction"], strict=True)}
    first = _assess(study, _delivery(study, values))
    assert first["data"]["status"] == "confirmed_within_model_set"
    revised_values = study["assessment"]["data"]["delivery"]["data"]["observations"]["data"]["values"]
    for offset, pin in [(0, first["sha256"]), (60, "0" * 64), (60, first["sha256"])]:
        late = _delivery(study, revised_values, offset=offset, supersedes=pin)
        with pytest.raises(ValueError, match="correct_forecast"):
            _assess(study, late)

        def check(packet, first=first, issued=issued):
            return correct_forecast(
                issued,
                first,
                packet,
                expected_sha256=issued["sha256"],
                assessment_sha256=first["sha256"],
                delivery_sha256=packet["sha256"],
            )

        if not offset or pin != first["sha256"]:
            with pytest.raises(ValueError, match="later correction"):
                check(late)
        else:
            assert check(late)["data"]["status"] == "contradicted"
    assert first["data"]["status"] == "confirmed_within_model_set"
    assert issue_forecast(**study["inputs"]) == issued


def test_original_errors_are_replayed_even_after_resealing(study):
    args = deepcopy(study["revision_inputs"])
    args["assessment"]["data"]["status"] = "confirmed_within_model_set"
    args["assessment"] = _seal(args["assessment"]["data"])
    args["pins"]["assessment"] = args["assessment"]["sha256"]
    with pytest.raises(ValueError, match="replay"):
        revise_forecast(**args)


def test_child_rejects_stale_vintage_wrong_history_and_reused_holdout(study):
    for key, replacement in (
        ("vintage", study["inputs"]["vintage"]),
        ("confirmation", study["inputs"]["confirmation"]),
    ):
        args = deepcopy(study["revision_inputs"])
        args[key] = replacement
        args["pins"][key] = replacement["sha256"]
        with pytest.raises(ValueError, match="predates|distinct sources"):
            revise_forecast(**args)
    args = deepcopy(study["revision_inputs"])
    args["plan"]["history_id"] = "unrelated"
    with pytest.raises(ValueError, match="same history"):
        revise_forecast(**args)


def test_disjoint_roles_calibration_and_digest_pins(study):
    for key in ("observed", "vintage", "selection", "confirmation"):
        args = deepcopy(study["inputs"])
        args["pins"][key] = "0" * 64
        with pytest.raises(ValueError, match="digest"):
            issue_forecast(**args)
    args = deepcopy(study["inputs"])
    args["pins"]["selection_available_s"] = args["plan"]["issued_s"] + 1
    with pytest.raises(ValueError, match="selection delivery"):
        issue_forecast(**args)
    args = deepcopy(study["inputs"])
    args["plan"]["history_id"] = args["confirmation"]["data"]["gates"]["unit_ids"][0]
    with pytest.raises(ValueError, match="calibration"):
        issue_forecast(**args)
    args = deepcopy(study["inputs"])
    args["plan"]["horizons"][1]["start_s"] = args["plan"]["horizons"][0]["end_s"]
    with pytest.raises(ValueError, match="disjoint"):
        issue_forecast(**args)


def test_unseen_results_cannot_change_choice_or_issued_effects(study):
    issued = study["issued"]
    assert issued["data"]["proposal"] is not None
    before = deepcopy(issued)
    outcome = study["assessment"]["data"]
    values = outcome["delivery"]["data"]["observations"]["data"]["values"]
    modified = _assess(study, _delivery(study, {k: v + 2 for k, v in values.items()}))
    assert modified["data"]["events"] != outcome["events"]
    assert issued == before == issue_forecast(**study["inputs"])
    for event, observed in zip(issued["data"]["events"], outcome["events"], strict=True):
        assert event["observed"] is None
        for c in observed["candidates"]:
            assert c["observed_minus_predicted_km"] == pytest.approx(
                observed["observed"]["range_km"] - c["predicted"]["range_km"]
            )
            if observed["distinct_epochs"] > 1:
                assert c["event_time_error_s"] == observed["observed"]["epoch_s"] - c["predicted"]["epoch_s"]


def test_cli_round_trip(study, tmp_path, capsys):
    def run(action, args, *flags):
        paths = []
        for k, v in args.items():
            path = tmp_path / (k + ".json")
            path.write_text(json.dumps(v, allow_nan=False), encoding="utf-8")
            paths.append(str(path))
        assert main([action, *paths, *flags]) == 0
        return json.loads(capsys.readouterr().out)

    issued = run("issue-forecast", study["inputs"])
    assert issued == study["issued"]
    delivery = study["assessment"]["data"]["delivery"]
    assessment = run(
        "assess-forecast",
        dict(issued=issued, delivery=delivery),
        "--sha256",
        issued["sha256"],
        "--delivery-sha256",
        delivery["sha256"],
    )
    assert assessment == study["assessment"]
    assert run(
        "verify-forecast",
        dict(issued=issued, assessment=assessment),
        "--sha256",
        issued["sha256"],
        "--assessment-sha256",
        assessment["sha256"],
    )["verified"]
    assert run("revise-forecast", study["revision_inputs"]) == study["child"]


def test_policy_substitution_and_opportunity_retiming_rejected(study):
    args = deepcopy(study["inputs"])
    args["plan"]["policies"]["active"]["parameters"]["events"][0]["epoch_s"] += 1
    with pytest.raises(ValueError, match="vintage and policy"):
        issue_forecast(**args)
    args = deepcopy(study["inputs"])
    args["plan"]["opportunities"]["cutoff_s"] += 1
    with pytest.raises(ValueError, match="Opportunity cutoff"):
        issue_forecast(**args)

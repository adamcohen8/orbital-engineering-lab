"""Bounded ORBINT policy-survey contracts and scientific accounting."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint import discovery, hypotheses, survey, survey_design
from sim.orbint import interface_search_store as store
from sim.orbint.delivery import _seal

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "tracking_od"


def _inputs(*, mode="exhaustive", budget_pairs=128):
    study = runpy.run_path(str(EXAMPLE / "policy_study.py"))
    request, discovery_snapshot, selection, confirmation = study["generate"]("altitude", expanded=True)
    request["models"] = [
        model
        for model in request["models"]
        if model["mechanism"]
        in {
            "passive_drift",
            "unknown",
            "measurement_bias",
            "catalog_discontinuity",
            "fixed_schedule",
            "period",
            "altitude",
            "ground_track",
            "single_correction",
        }
    ]
    return (
        dict(
            request=request,
            snapshot=discovery_snapshot,
            expected_sha256=discovery_snapshot["sha256"],
            offsets_km_km_s=[[i * 1e-5, 0, 0, 0, 0, 0] for i in range(-8, 8)],
            mode=mode,
            budget_pairs=budget_pairs,
        ),
        selection,
        confirmation,
    )


def _plan(**kwargs):
    inputs, _selection, _confirmation = _inputs(**kwargs)
    return survey_design.compile_survey(**inputs)


def _run_targeted(root):
    inputs, selection, confirmation = _inputs(mode="targeted", budget_pairs=8)
    plan = survey_design.compile_survey(**inputs)
    state = survey.start(root, plan, plan["sha256"])
    while state["status"] == "running":
        args = dict(root=root, handle=state["handle"], generation=state["generation"])
        if state["stage"] != "advance_survey":
            snapshot = selection if state["stage"] == "rank_survey" else confirmation
            args.update(snapshot=snapshot, expected_sha256=snapshot["sha256"])
        state = survey.dispatch(state["stage"], args)
    return state


def test_128_pair_stream_matches_an_independent_enumeration():
    plan = _plan()
    data = plan["data"]
    expected = [(model_id, draw) for draw in range(len(data["draws"])) for model_id in data["order"]]
    assert list(survey_design.pairs(data)) == expected
    assert len(expected) == data["counts"]["pairs"] == 128
    assert len(set(expected)) == 128
    assert survey_design.compile_survey(**_inputs()[0]) == plan


def test_aliases_share_one_physical_policy_and_do_not_inflate_concepts():
    inputs, _selection, _confirmation = _inputs()
    altitude = next(model for model in inputs["request"]["models"] if model["mechanism"] == "altitude")
    alias = copy.deepcopy(altitude)
    alias["id"] = "altitude_alias"
    alias["study_weight"] = 0.25
    inputs["request"]["models"].append(alias)
    plan = survey_design.compile_survey(**inputs)["data"]
    assert plan["counts"]["proposals"] == 10
    assert plan["counts"]["concepts"] == 8
    assert plan["counts"]["policies"] == 8
    physical = next(model for model in plan["models"].values() if model["mechanism"] == "altitude")
    assert [alias["id"] for alias in physical["aliases"]] == ["altitude", "altitude_alias"]


def test_targeted_mode_reports_partial_coverage_without_claiming_exhaustive_search():
    targeted = _plan(mode="targeted", budget_pairs=8)["data"]
    exhaustive = _plan(mode="exhaustive", budget_pairs=8)["data"]
    assert targeted["status"] == "planned"
    assert targeted["counts"]["scheduled"] == 8
    assert targeted["counts"]["deferred"] == 120
    assert targeted["strategy"]["mode"] == "targeted"
    assert targeted["strategy"]["adaptive_rounds"] == 0
    assert any(issue["status"] == "budget_exhausted" for issue in exhaustive["issues"])
    assert exhaustive["status"] == "blocked"


def test_control_commands_pause_resume_and_cancel_between_batches(tmp_path):
    plan = _plan(mode="targeted", budget_pairs=8)
    state = survey.start(str(tmp_path), plan, plan["sha256"])
    state = survey.dispatch(
        "control_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            command="pause",
        ),
    )
    assert state["status"] == "paused"
    state = survey.dispatch(
        "control_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            command="resume",
        ),
    )
    assert state["status"] == "running"
    state = survey.dispatch(
        "control_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            command="cancel",
        ),
    )
    assert state["status"] == "cancelled"


def test_targeted_run_preserves_controls_fresh_confirmation_and_retry_accounting(tmp_path):
    inputs, selection, confirmation = _inputs(mode="targeted", budget_pairs=8)
    plan = survey_design.compile_survey(**inputs)
    state = survey.start(str(tmp_path), plan, plan["sha256"])
    state = survey.dispatch(
        "advance_survey",
        dict(root=str(tmp_path), handle=state["handle"], generation=state["generation"]),
    )
    with pytest.raises(ValueError):
        survey.dispatch(
            "rank_survey",
            dict(
                root=str(tmp_path),
                handle=state["handle"],
                generation=state["generation"],
                snapshot=selection,
                expected_sha256="0" * 64,
            ),
        )
    failed = survey.inspect(str(tmp_path), state["handle"])
    assert failed["generation"] == state["generation"]
    assert failed["attempts"][-1]["status"] == "failed"
    assert failed["cost"]["failures"] == 1
    state = survey.dispatch(
        "rank_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            snapshot=selection,
            expected_sha256=selection["sha256"],
        ),
    )
    assert state["stage"] == "confirm_survey"
    state = survey.dispatch(
        "confirm_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            snapshot=confirmation,
            expected_sha256=confirmation["sha256"],
        ),
    )
    assert state["status"] == "complete"
    assert state["intent_established"] is False
    assert state["cost"]["pair_completed"] == 16
    assert state["cost"]["retries"] == 1
    assert state["selection"]["challenge"]["action"].startswith("Use a fresh")
    assert state["confirmation"]["coverage"] == 8 / 128


def test_corrupt_committed_result_is_not_silently_reused(tmp_path):
    inputs, selection, _confirmation = _inputs(mode="targeted", budget_pairs=8)
    plan = survey_design.compile_survey(**inputs)
    state = survey.start(str(tmp_path), plan, plan["sha256"])
    state = survey.dispatch(
        "advance_survey", dict(root=str(tmp_path), handle=state["handle"], generation=state["generation"])
    )
    state = survey.dispatch(
        "rank_survey",
        dict(
            root=str(tmp_path),
            handle=state["handle"],
            generation=state["generation"],
            snapshot=selection,
            expected_sha256=selection["sha256"],
        ),
    )
    path = survey._path(str(tmp_path), state["handle"])
    current = store.load(path)
    rank_pin = current["batches"][0]["rank"]
    rank_path = store.location(path.parent, rank_pin)
    rank_path.write_text("{}")
    with pytest.raises(ValueError):
        survey.dispatch(
            "confirm_survey",
            dict(
                root=str(tmp_path),
                handle=state["handle"],
                generation=state["generation"],
                snapshot=selection,
                expected_sha256=selection["sha256"],
            ),
        )
    receipt = survey.inspect(str(tmp_path), state["handle"])
    assert receipt["attempts"][-1]["status"] == "failed"
    assert receipt["cost"]["failures"] == 1


def test_large_design_is_partitioned_into_bounded_batches_without_running_it(tmp_path, monkeypatch):
    inputs, _selection, _confirmation = _inputs(mode="targeted", budget_pairs=64)
    base = next(model for model in inputs["request"]["models"] if model["mechanism"] == "measurement_bias")
    for i in range(24):
        model = copy.deepcopy(base)
        model["id"] = f"measurement_bias_{i:02d}"
        model["parameters"]["offset_km_km_s"] = [0.01 + (i + 1) * 1e-4, 0, 0, 0, 0, 0]
        inputs["request"]["models"].append(model)
    plan = survey_design.compile_survey(**inputs)
    assert plan["data"]["counts"]["policies"] > 30
    state = survey.start(str(tmp_path), plan, plan["sha256"])
    path = survey._path(str(tmp_path), state["handle"])
    state = store.load(path)

    monkeypatch.setattr(
        survey.discovery,
        "discover",
        lambda *args, **kwargs: _seal(dict(schema=discovery.SEARCH, stub=True)),
    )
    monkeypatch.setattr(
        survey.hypotheses,
        "_issue",
        lambda *args, **kwargs: _seal(dict(schema=hypotheses.ISSUE, issues=[], stub=True)),
    )
    survey._issue(path, state)
    assert state["batches"][-1]["start"] == 0
    assert state["batches"][-1]["end"] == 30
    survey._issue(path, state)
    assert state["batches"][-1]["start"] == 30
    assert state["batches"][-1]["end"] == plan["data"]["counts"]["policies"]
    store.commit(path, state)
    width = len(plan["data"]["order"])
    for position, expected in [(width - 1, [30]), (width, [0]), (width + 30, [30]), (64, [])]:
        page = survey.inspect(str(tmp_path), plan["sha256"], offset=position, limit=1)
        assert [b["start"] for b in page["receipts"]] == expected
    wrap = survey.inspect(str(tmp_path), plan["sha256"], offset=width - 1, limit=2)
    assert len(wrap["receipts"]) == 2
    assert len(state["batches"]) == 2


def test_calibration_is_protocol_bound_and_uses_search_maxima():
    protocol = canonical_digest({"survey": "v1", "mode": "targeted"})
    controls = [
        dict(history_sha256=canonical_digest({"control": i}), protocol_sha256=protocol, gains_nats=gains)
        for i, gains in enumerate(([0.1, 0.4], [0.2, 0.3], [0.05]))
    ]
    result = survey.calibrate(controls, 0.35, protocol)
    assert result["null_searches"] == 3
    assert result["exceedances"] == 1
    assert result["control_maxima_nats"] == [0.4, 0.3, 0.05]
    assert result["empirical_tail"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="distinct control"):
        survey.calibrate(controls + [controls[0]], 0.35, protocol)
    with pytest.raises(ValueError, match="distinct control"):
        survey.calibrate(controls, 0.35, canonical_digest({"survey": "other"}))

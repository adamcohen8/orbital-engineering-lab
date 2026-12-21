"""Closed declarations and independent held-out Cartesian mapping observations."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.__main__ import main
from sim.orbint.delivery import _seal
from sim.orbint.hypotheses import confirm_models, inspect_models, issue_models, rank_models, verify_models

EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/policy_study.py"))
generate = EXAMPLE["generate"]
policy = EXAMPLE["policy"]


def _test_windows(issue, b, c):
    ranking = rank_models(issue, b, selection_sha256=b["sha256"], expected_sha256=issue["sha256"])
    result = confirm_models(issue, ranking, c, later_sha256=c["sha256"], expected_sha256=ranking["sha256"])
    return result["data"]["summary"]


def _forecasts(issue):
    return issue["data"]["search"]["data"]["issued"]["data"]["forecasts"]


@pytest.fixture(scope="module")
def mapping():
    q, a, b, c = generate("altitude")
    record = issue_models(a, q, expected_sha256=a["sha256"])
    return q, a, b, c, record


def test_separable_and_missing_policy(mapping):
    q, a, b, c, record = mapping
    assert record["data"]["status"] == "issued"
    assert _test_windows(record, b, c)["supported_mechanisms"] == ["altitude"]
    _, same, fault_selection, fault_confirmation = generate("navigation_fault")
    assert same == a
    fault = _test_windows(record, fault_selection, fault_confirmation)
    assert fault["outcome"] == "no_supported_hypothesis"
    assert fault["unknown_required"] and not fault["intent_established"]
    assert not fault["supported_mechanisms"]
    assert all(not item["adequate"] for item in fault["confirmation"]["evidence"])


def test_seals_windows_and_input_binding(mapping):
    q, a, b, c, record = mapping
    with pytest.raises(ValueError, match="before confirmation"):
        rank_models(record, c, selection_sha256=c["sha256"], expected_sha256=record["sha256"])
    altered = deepcopy(record)
    _forecasts(altered)[0]["predictions"][0][0] += 1.0
    with pytest.raises(ValueError, match="digest"):
        rank_models(altered, b, selection_sha256=b["sha256"], expected_sha256=record["sha256"])
    with pytest.raises(ValueError, match="digest"):
        verify_models(a, q, altered, expected_sha256=altered["sha256"])
    rank = rank_models(record, b, selection_sha256=b["sha256"], expected_sha256=record["sha256"])
    with pytest.raises(ValueError, match="digest"):
        confirm_models(record, rank, c, later_sha256=c["sha256"], expected_sha256=record["sha256"])


@pytest.mark.parametrize(
    "case,expected", [("precise_track", "ground_track"), ("quiet", "passive_drift"), ("equivalent", None)]
)
def test_independent_generators(case, expected):
    q, a, b, c = generate(case)
    record = issue_models(a, q, expected_sha256=a["sha256"])
    summary = _test_windows(record, b, c)
    assert summary["supported_mechanisms"] == ([expected] if expected else [])
    if expected is None:
        assert summary["outcome"] == "ambiguous"
        names = {m["id"]: m["mechanism"] for m in record["data"]["models"]}
        assert {"period", "altitude"} in [{names[k] for k in pair} for pair in summary["equivalent_groups"]]
        alias = deepcopy(q)
        alias["models"].reverse()
        for i, row in enumerate(alias["models"]):
            row.update(id=f"model-{i}", study_weight=i + 100)
        alias["models"].append(dict(alias["models"][0], id="copy"))
        other = issue_models(a, alias, expected_sha256=a["sha256"])
        assert _forecasts(other) == _forecasts(record)
        assert _test_windows(other, b, c) == summary


def test_schedule_and_single_event_agree_then_diverge():
    q, a, b, c = generate("fixed_schedule", expanded=True)
    record = issue_models(a, q, expected_sha256=a["sha256"])
    assert not record["data"]["issues"]
    paths = {entry["variant"]["kind"]: entry for entry in _forecasts(record)}
    assert paths["single_correction"]["predictions"][:6] == paths["fixed_schedule"]["predictions"][:6]
    assert paths["single_correction"]["predictions"][6:] != paths["fixed_schedule"]["predictions"][6:]
    assert paths["measurement_bias"]["predictions"] == paths["catalog_discontinuity"]["predictions"]
    assert paths["density_change"]["predictions"] != paths["passive_drift"]["predictions"]
    assert paths["science_sequence"]["predictions"] == paths["passive_drift"]["predictions"]
    assert paths["science_sequence"]["variant"]["decisions"][1]["observation_enabled"]
    assert all(d["normal_sign"] in (-1, 0, 1) for d in paths["local_solar_time"]["variant"]["decisions"])
    summary = _test_windows(record, b, c)
    assert summary["outcome"] == "ambiguous"
    assert summary["selection"]["margin_nats"] == 0
    assert summary["confirmation"]["preferred_ids"] == paths["fixed_schedule"]["ids"]


def test_capability_gap_and_absent_science_input(mapping, tmp_path, capsys):
    q, a, *_ = mapping
    q = deepcopy(q)
    q["models"] += [
        policy("new_physics"),
        policy(
            "science_sequence",
            "polar",
            navigation="absent",
            phases=[dict(mode="observation", opportunities=1, latitude_deg=[65, 90])],
        ),
    ]
    for name, body in (("snapshot", a), ("study", q)):
        (tmp_path / name).write_text(json.dumps(body))
    main(["inspect-models", str(tmp_path / "snapshot"), str(tmp_path / "study")])
    report = json.loads(capsys.readouterr().out)
    assert not report["ready"]
    assert [issue["status"] for issue in report["issues"]] == ["capability_gap", "missing_context"]


@pytest.mark.parametrize(
    "mutation",
    [
        {"mechanism": "os.system"},
        {"parameters": {"module": "bad"}},
        {"path": "/tmp/script.py"},
        {"study_weight": True},
        {"parameters": {"events": [{"at_s": 24000}]}},
    ],
)
def test_closed_policy_vocabulary(mapping, mutation):
    q, a, *_ = mapping
    q = deepcopy(q)
    q["models"][0].update(mutation)
    with pytest.raises(ValueError):
        inspect_models(a, q)


def test_failed_controller_does_not_promote_competitors():
    q, a, b, _ = generate("altitude")
    q["navigation"]["offline"] = dict(q["navigation"]["nominal"], latency_s=9000)
    q["models"].append(policy("altitude", "offline", navigation="offline"))
    record = issue_models(a, q, expected_sha256=a["sha256"])
    assert record["data"]["status"] == "review_required"
    assert any(e["status"] == "navigation_unavailable" for e in record["data"]["issues"])
    with pytest.raises(ValueError, match="incomplete"):
        rank_models(record, b, selection_sha256=b["sha256"], expected_sha256=record["sha256"])


def test_vehicle_matched_contrasts_and_equal_objectives():
    q = EXAMPLE["resource_study"]()
    _, a, b, c = generate("fixed_schedule")
    issue = issue_models(a, q, expected_sha256=a["sha256"])
    summary = _test_windows(issue, b, c)
    assert summary["outcome"] == "ambiguous"
    rows = summary["vehicle_sensitivity"]
    assert len(rows) == 6
    assert any(r["score_reversal"] for r in rows)
    assert not any(r["adequate_reversal"] for r in rows)
    assert any(any(v["delta_nats"] == 0 for v in r["vehicles"]) for r in rows)


def test_matched_navigation_counterfactuals(mapping):
    _, a, b, c, _ = mapping
    issue = issue_models(a, EXAMPLE["navigation_study"](), expected_sha256=a["sha256"])
    assert issue["data"]["status"] == "issued"
    labels = {m["id"]: m["aliases"][0]["id"] for m in issue["data"]["models"]}
    paths = {labels[f["ids"][0]]: f["variant"]["decisions"] for f in _forecasts(issue)}
    assert paths["altitude"][0]["belief"] == paths["period"][0]["belief"]
    assert paths["altitude"][0] == paths["altitude_outage"][0]
    assert paths["altitude_outage"][1]["belief"]["status"] == "held"
    assert paths["altitude_delayed"][0]["belief"]["status"] == "propagated"
    assert paths["altitude_biased"][0]["pulses"] != paths["altitude"][0]["pulses"]
    assert _test_windows(issue, b, c)["outcome"] == "ambiguous"


def test_reserved_snapshots_require_independent_pins(mapping, tmp_path, capsys):
    _, _, b, c, issue = mapping

    def substitute(snapshot):
        data = deepcopy(snapshot["data"])
        data["problem"]["measurements"][-1]["vector"][0] += 5.0
        return _seal(data)

    rank = rank_models(issue, b, expected_sha256=issue["sha256"], selection_sha256=b["sha256"])
    with pytest.raises(ValueError, match="digest"):
        rank_models(issue, substitute(b), expected_sha256=issue["sha256"], selection_sha256=b["sha256"])
    with pytest.raises(ValueError, match="digest"):
        confirm_models(issue, rank, substitute(c), expected_sha256=rank["sha256"], later_sha256=c["sha256"])
    with pytest.raises(ValueError, match="Pin the selection"):
        rank_models(issue, b, expected_sha256=issue["sha256"], selection_sha256=None)
    with pytest.raises(ValueError, match="Pin the confirmation"):
        confirm_models(issue, rank, c, expected_sha256=rank["sha256"], later_sha256="")
    for name, packet in (("issue", issue), ("rank", rank), ("selection", b), ("later", c)):
        (tmp_path / name).write_text(json.dumps(packet))
    for action, paths, pin, flag, snapshot in (
        ("rank-models", ("issue", "selection"), issue, "--selection-sha256", b),
        ("confirm-models", ("issue", "rank", "later"), rank, "--later-sha256", c),
    ):
        args = [action, *(str(tmp_path / name) for name in paths), "--sha256", pin["sha256"]]
        with pytest.raises(SystemExit):
            main(args)
        assert flag in capsys.readouterr().err
        with pytest.raises(SystemExit):
            main([*args, flag, pin["sha256"]])
        assert "digest mismatch" in capsys.readouterr().err
        main([*args, flag, snapshot["sha256"]])
        assert json.loads(capsys.readouterr().out)["sha256"]

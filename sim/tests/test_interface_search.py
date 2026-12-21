"""Durable scientific stages and recovery controls using the open mapping study."""

import runpy
from pathlib import Path

import pytest

from sim.orbint import hypotheses
from sim.orbint import interface_search_store as store
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.interface import execute

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/tracking_od/policy_study.py"


def sample():
    request, a, b, c = runpy.run_path(str(EXAMPLE))["generate"]("altitude")
    args = dict(snapshot=a, request=request, expected_sha256=a["sha256"], max_models=12, confirmation_reserve=12)
    return args, b, c


def call(name, **args):
    response = execute(name, inputs=args, full=True)
    assert response["ok"], response
    return response["result"]


def test_planning_never_executes_or_accepts_unbounded_work(tmp_path, monkeypatch):
    args, _, _ = sample()
    monkeypatch.setattr(hypotheses, "issue_models", lambda *_a, **_kw: pytest.fail("Unexpected simulation"))
    plan = call("plan_search", **args)
    assert plan["data"]["status"] == "planned"
    assert call("plan_search", **dict(args, confirmation_reserve=0))["data"]["status"] == "budget_exhausted"
    ids = [args["snapshot"]["data"]["problem"]["measurements"][0]["measurement_id"]]
    base = args["request"]["models"][0]
    proposal = dict(args, evidence_ids=ids, proposal=dict(base, id="alias"), falsifier="Check the reserved range")
    assert call("propose_round", **proposal)["duplicates"] == 1
    proposal["proposal"]["mechanism"] = "unregistered"
    assert call("propose_round", **proposal)["status"] == "unsupported"
    proposal["evidence_ids"] = ["future"]
    assert not execute("propose_round", inputs=proposal)["ok"]
    args["request"]["plan"].update(method="exhaustive", per_family=None)
    assert call("plan_search", **args)["data"]["status"] == "budget_exhausted"
    plan["data"]["cost"]["policies"] = 0
    assert not execute("start_search", inputs=dict(root=str(tmp_path), plan=plan, expected_sha256=plan["sha256"]))["ok"]
    assert not list(tmp_path.iterdir())


def test_ordered_science_and_lost_responses(tmp_path, monkeypatch):
    args, b, c = sample()
    plan = call("plan_search", **args)
    root = str(tmp_path)
    start = dict(root=root, plan=plan, expected_sha256=plan["sha256"])
    receipt = call("start_search", **start)
    assert call("start_search", **start) == receipt
    key = dict(root=root, handle=receipt["handle"])
    assert "confirmation" not in call("inspect_search", **key)
    paused = call("pause_search", **key, generation=0)
    assert not execute("advance_search", inputs=dict(key, generation=1))["ok"]
    assert call("pause_search", **key, generation=0) == paused
    call("resume_search", **key, generation=1)
    issued = call("advance_search", **key, generation=2)
    assert issued["stage"] == "rank_search"
    monkeypatch.setattr(hypotheses, "issue_models", lambda *_a, **_kw: pytest.fail("Unexpected reissue"))
    assert call("advance_search", **key, generation=2) == issued
    assert not execute("cancel_search", inputs=dict(key, generation=2))["ok"]
    call("rank_search", **key, generation=3, snapshot=b, expected_sha256=b["sha256"])
    page = call("inspect_search", **key, limit=2)
    assert "confirmation" not in page and page["next_offset"] == 2
    assert page["confirmed_ids"] == []
    assert not execute("confirm_search", inputs=dict(key, generation=4, snapshot=c, expected_sha256=b["sha256"]))["ok"]
    call("confirm_search", **key, generation=4, snapshot=c, expected_sha256=c["sha256"])
    final = call("inspect_search", **key)
    (winner,) = final["confirmed_ids"]
    assert final["status"] == "complete" and final["strongest_alternative"]["ids"] != [winner]
    trial = call("inspect_search", **key, trial_id=winner)["trial"]
    assert trial["model"]["mechanism"] == "altitude"
    assert trial["confirmation"]["rows"][0]["measurement_id"]
    assert trial["confirmation"]["score"]["adequate"]
    assert call("compare_searches", root=root, left=key["handle"], right=key["handle"])["status"] == "matched"


def test_interrupted_publication_and_cancel(tmp_path, monkeypatch):
    args, _, _ = sample()
    plan = call("plan_search", **args)
    root = str(tmp_path)
    call("start_search", root=root, plan=plan, expected_sha256=plan["sha256"])
    key = dict(root=root, handle=plan["sha256"])

    def fail(*args):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store.os, "replace", fail)
        assert not execute("pause_search", inputs=dict(key, generation=0))["ok"]
    assert call("inspect_search", **key)["generation"] == 0
    assert call("cancel_search", **key, generation=0)["status"] == "cancelled"
    assert not execute("resume_search", inputs=dict(key, generation=1))["ok"]
    assert not execute("inspect_search", inputs=dict(key, limit=101))["ok"]
    store.location(**key).write_text("{}")
    assert not execute("inspect_search", inputs=key)["ok"]


def sparse_sample():
    """Decimate discovery only and omit the generating policy from the test set."""

    ex = EXAMPLE.parent
    archive, _ = runpy.run_path(str(ex / "stationkeeping.py"))["generate"]("altitude")
    data = archive["data"]
    p = data["problem"]
    p["measurements"] = [r for i, r in enumerate(p["measurements"]) if i % 4 == 0 or i > 32]
    arc = delivery_packet(
        p,
        available_s={r["measurement_id"]: r["time_s"] for r in p["measurements"]},
        model_available_s=0,
        independent_epochs=True,
    )
    a, b, c = [select_snapshot(arc, cutoff_s=t) for t in (19200, 26400, 32400)]
    req = runpy.run_path(str(ex / "policy_study.py"))["declaration"]("quiet")
    req["plan"].update(method="exhaustive", per_family=None)
    return dict(request=req, snapshot=a, expected_sha256=a["sha256"], max_models=5, confirmation_reserve=5), b, c


def test_exhaustive_grid_with_an_omitted_policy(tmp_path):
    args, b, c = sparse_sample()
    proposal = call(
        "propose_round",
        **args,
        proposal=args["request"]["models"][0],
        evidence_ids=[args["snapshot"]["data"]["problem"]["measurements"][0]["measurement_id"]],
        falsifier="Reject on independent observations",
    )
    plan = proposal["plan"]
    assert plan["data"]["cost"]["grid_slots"] == 38
    key = dict(root=str(tmp_path), handle=plan["sha256"])
    call("start_search", root=key["root"], plan=plan, expected_sha256=key["handle"])
    call("advance_search", **key, generation=0)
    call("rank_search", **key, generation=1, snapshot=b, expected_sha256=b["sha256"])
    call("confirm_search", **key, generation=2, snapshot=c, expected_sha256=c["sha256"])
    result = call("inspect_search", **key)
    assert result["outcome"] == "no_supported_hypothesis" and result["confirmed_ids"] == []
    assert result["proposal_review"]["falsifier"] == "Reject on independent observations"

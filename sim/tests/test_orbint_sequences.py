"""Joint discovery, recurrence against stopping, and evidence separation."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.competition import issue
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.discovery import confirm, discover, rank
from sim.orbint.sequences import _indices, slots

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
PLAN = json.loads((EXAMPLES / "sequences.json").read_bytes())
generate = runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"]


def archive(times, case="trims", seed=811):
    p, a, _ = generate(case, seed=seed, trim_epochs_s=times, trim_m_s=0.012, density_factor=3)
    return delivery_packet(p, available_s=a, model_available_s=0, independent_epochs=True)


def replay(data, plan=PLAN, cut=10800):
    early = select_snapshot(data, cutoff_s=cut)
    search = discover(early, plan, expected_sha256=early["sha256"])
    rank_input = select_snapshot(data, cutoff_s=plan["selection_s"][-1])
    ranking = rank(search, rank_input, expected_sha256=search["sha256"])
    end = select_snapshot(data, cutoff_s=plan["confirmation_s"][-1])
    return search, ranking, confirm(search, ranking, end, expected_sha256=ranking["sha256"])


@pytest.fixture(scope="module")
def pair():
    return [replay(archive(times)) for times in [[3000, 6000, 9000, 12000], [3000, 6000, 9000]]]


def test_no_future_leak_and_reversed_behavior(pair):
    repeat, stop = pair
    assert repeat[0] == stop[0]
    assert repeat[1] != stop[1]
    assert repeat[2]["summary"]["recurrence"] == "one_repeat_supported"
    assert stop[2]["summary"]["recurrence"] == "stopping_preferred"
    assert stop[2]["summary"]["confirmed_ids"] == ["sequence"]
    search = repeat[0]["data"]
    ledger = search["search"]
    assert ledger["grid_size"] == 543 and ledger["unsearched"] == 0
    assert [level["searched"] for level in ledger["sequence_search"]] == [91, 286]
    assert ledger["total_fit_attempts"] == ledger["exact_count"] + 1
    issued = search["issued"]["data"]
    pattern = issued["pattern"]
    assert pattern["status"] == "forecast_issued"
    assert pattern["next_event"]["at_s"] == 12000
    assert [t["at_s"] for t in pattern["candidate_timeline"]] == [3000, 6000, 9000]
    assert pattern["candidate_timeline"][0]["bracket_ids"] == ["pv-2400", "pv-3000"]
    models = {f["ids"][0]: f for f in issued["forecasts"]}
    for key in ("filtered_state", "filtered_covariance", "fit_log_score", "impulse_uncertainty"):
        assert models["recurrence"][key] == models["sequence"][key]
    assert models["recurrence"]["predictions"][0] == models["sequence"]["predictions"][0]
    assert models["recurrence"]["predictions"][1] != models["sequence"]["predictions"][1]
    for name in ("sequence", "recurrence"):
        f = models[name]
        u = f["impulse_uncertainty"]
        assert np.array(u["covariance"]).shape == (9, 9)
        assert np.any(np.array(u["covariance"])[:3, 3:] != 0)
        assert u["events"][0]["time_sigma_s"] is None
        delta = np.array(f["joint_covariance"]) - f["conditional_joint_covariance"]
        assert np.linalg.eigvalsh(delta).min() > -1e-15
        assert np.any(delta[:18, 18:] != 0)


def test_reject_external_commands_or_modified_pattern(pair):
    s = pair[0][0]
    data = archive([3000, 6000, 9000])
    with pytest.raises(ValueError):
        issue(select_snapshot(data, cutoff_s=10800), s["data"]["issued"]["data"]["design"])
    tampered = deepcopy(s)
    tampered["data"]["issued"]["data"]["pattern"]["next_event"]["at_s"] += 5
    with pytest.raises(ValueError, match="digest"):
        rank(tampered, select_snapshot(data, cutoff_s=12600), expected_sha256=s["sha256"])


def test_pre_event_tie_never_confirms():
    plan = dict(PLAN, selection_s=[11400], confirmation_s=[12000, 12600, 13200, 13800, 14400])
    _, _, report = replay(archive([3000, 6000, 9000, 12000]), plan)
    summary = report["summary"]
    assert ["recurrence", "sequence"] in summary["selection"]["equivalent_predictions"]
    assert summary["outcome"] == "ambiguous" and not summary["confirmed_ids"]
    assert summary["recurrence"] == "unresolved"


@pytest.mark.parametrize(
    "case,times,cut,status,winner",
    [
        ("trims", [3000, 7800], 10800, "too_few_intervals", ["sequence"]),
        ("trims", [1800, 6600, 9000], 10800, "irregular_timing", ["sequence"]),
        ("passive", None, 10800, "insufficient_separation", []),
        ("density", None, 28800, "insufficient_separation", ["density"]),
    ],
)
def test_controls(case, times, cut, status, winner):
    plan = dict(PLAN, selection_s=[cut + 600 * i for i in (1, 2, 3)], confirmation_s=[cut + 600 * i for i in (4, 5, 6)])
    s, _, r = replay(archive(times, case), plan, cut)
    summary = r["summary"]
    assert summary["pattern"]["status"] == status
    assert summary["confirmed_ids"] == winner
    assert summary["recurrence"] == "not_tested"
    assert "next_event" not in summary["pattern"]
    assert s["data"]["search"]["total_fit_attempts"] == s["data"]["search"]["exact_count"]


def test_refined_sequence_joint_covariance():
    s, _, _ = replay(archive([3210, 6210, 9210, 12210]), dict(PLAN, impulse_refinement="continuous"))
    data = s["data"]
    model = next(f for f in data["issued"]["data"]["forecasts"] if f["ids"] == ["sequence"])
    u = model["impulse_uncertainty"]
    assert len(u["events"]) == 3 and np.shape(u["covariance"]) == (12, 12)
    assert all(e["time_sigma_s"] > 0 for e in u["events"])
    assert all(level["phases_per_slot"] == 2 for level in data["search"]["sequence_search"])
    for trial in data["search"]["trials"]:
        if trial["kind"] == "sequence":
            assert trial["weighted_sse"] <= trial["grid_weighted_sse"] + 1e-6
            for interval, e in zip(trial["intervals_s"], trial["variant"]["events"], strict=True):
                assert interval[0] < e["at_s"] <= interval[1]


def test_bounded_enumeration():
    assert slots(4, 3) == 0
    assert len(list(_indices(15, 3, []))) == slots(15, 3)
    expanded = list(_indices(100, 3, [(2, 4), (2, 6)]))
    assert expanded == sorted(set(expanded)) and len(expanded) < slots(100, 3)
    assert all(min(np.diff(e)) >= 2 for e in expanded)
    snap = select_snapshot(archive(None, "passive"), cutoff_s=4800)
    plan = dict(PLAN, method="exhaustive", per_family=None)
    ledger = discover(snap, plan)["data"]["search"]
    assert ledger["unsearched"] == 0
    assert ledger["grid_size"] == ledger["exact_count"] + ledger["rejected_count"]
    with pytest.raises(ValueError, match="limit 64"):
        discover(select_snapshot(archive(None, "passive"), cutoff_s=10800), plan)


def test_no_truth_hints_and_preflight():
    snap = select_snapshot(archive(None, "passive"), cutoff_s=10800)
    for bad in (
        dict(max_events=True),
        dict(max_events=5),
        dict(max_interval_deviation_s=-1),
        dict(max_relative_scatter=1.1),
        dict(events=[3000, 6000, 9000]),
    ):
        with pytest.raises(ValueError):
            discover(snap, dict(PLAN, sequence=dict(PLAN["sequence"], **bad)))
    for bad in ([30, 30], [60, 30], [5], [True], [], [90000]):
        with pytest.raises(ValueError, match="trim epochs"):
            generate("trims", trim_epochs_s=bad)


def test_density_scale_error_propagates_into_forecast():
    cut = 28800
    plan = dict(PLAN, selection_s=[29400, 30000, 30600], confirmation_s=[31200, 31800, 32400])
    s, _, r = replay(archive(None, "density", seed=932), plan, cut)
    models = {f["ids"][0]: f for f in s["data"]["issued"]["data"]["forecasts"]}
    assert r["summary"]["confirmed_ids"] == ["density"]
    for name in ["density", "bias", "impulse", "sequence"]:
        f = models[name]
        delta = np.array(f["joint_covariance"]) - f["conditional_joint_covariance"]
        assert np.any(delta[:18, 18:] != 0)
        assert np.linalg.eigvalsh(delta).min() > -1e-13
    assert models["density"]["parameter_uncertainty"]["parameter_order"] == ["density_factor"]


def test_one_cycle_scope_and_scatter():
    early = select_snapshot(archive([3000, 6000, 9000]), cutoff_s=10800)
    for plan, reason in [
        (dict(PLAN, sequence=dict(PLAN["sequence"], max_relative_scatter=0)), "inconsistent_vectors"),
        (dict(PLAN, selection_s=[11100], confirmation_s=[11400]), "no_future_opportunity"),
        (dict(PLAN, confirmation_s=[15000]), "multiple_future_opportunities"),
    ]:
        frozen = discover(early, plan)["data"]["issued"]["data"]
        assert frozen["pattern"]["status"] == reason
        assert not any(f["ids"] == ["recurrence"] for f in frozen["forecasts"])

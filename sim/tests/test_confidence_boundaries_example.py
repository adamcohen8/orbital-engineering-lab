"""Small end-to-end checks of OEL-owned cases, clocks and campaign isolation."""

import json

import pytest

from examples.engineering_confidence import boundaries, confirmation
from sim import SimulationWorkspace
from sim.analysis.confidence_boundary import boundary_plan


def test_scheduled_image_deadline_crossing_and_history_audit(tmp_path, monkeypatch):
    packet, audit = boundaries.investigate(tmp_path, "imaging")
    (transition,) = [c for c in packet["cells"] if c["transition"]]
    assert transition["status"] == "discontinuous"
    assert transition["bounds"][0][0] < 95 == transition["bounds"][0][1]
    assert transition["widths"][0] <= 0.125
    assert transition["limiting_requirements"] == ["deliver"]
    late, prompt = packet["holdouts"]
    assert late["status"] == "failed" and prompt["status"] == "passed"
    assert (
        late["observation"]["evidence"]["final_storage_bytes"]
        == prompt["observation"]["evidence"]["delivered_bytes"]
        > 0
    )
    assert audit["status"] == "stable_on_selected_cases"
    for row in audit["results"].values():
        assert [r["effective_resolution"] for r in row["evidence"]["records"]] == [120, 60, 30]
    monkeypatch.setattr(boundaries, "_imaging", lambda *a: pytest.fail("solver called during replay"))
    assert boundaries.investigate(tmp_path, "imaging", verify=True) == (packet, audit)


@pytest.mark.parametrize("include_thermal_trip", [False, True], ids=["stable", "trip-shifts"])
def test_computing_candidate_is_frozen_before_new_draws(tmp_path, monkeypatch, include_thermal_trip):
    discovery = tmp_path / "discovery"
    fixed = tmp_path / "fixed"
    original = boundaries.compute_plan
    design = boundaries.sensitivity_design

    def grid(base, inputs, **kwargs):
        # Exercise the handoff below the trip threshold and the refusal on
        # the original grid. Keep both holdouts and all audit tolerances.
        if not include_thermal_trip:
            inputs = [dict(row, high=270000) if row["id"] == "power" else row for row in inputs]
        return design(base, inputs, **kwargs)

    def reduced(response):
        plan = original(response)
        args = {k: v for k, v in plan.items() if k not in ("plan_sha256", "schema_version")}
        # Source digests change the random draw. Include all eligible grid
        # points so the high-load thermal trip is always examined.
        if include_thermal_trip:
            args["source"]["audit"].update(max_cases=9, max_calls=27)
        return boundary_plan(**(args | dict(max_calls=11)))

    monkeypatch.setattr(boundaries, "sensitivity_design", grid)
    monkeypatch.setattr(boundaries, "compute_plan", reduced)
    packet, screen = boundaries.investigate(discovery, "monitor")
    assert packet["confirmation_trials"] == 0 and screen["added_trials"] == 0
    assert len(packet["cases"]) == 9 and len(packet["holdouts"]) == 2
    assert all(r["status"] in ("passed", "failed") for r in packet["cases"])
    if include_thermal_trip:
        trip = next(r for r in packet["cases"] if r["point"] == {boundaries.AREA: 400, boundaries.LOAD: 290000})
        assert trip["case_id"] in screen["blocked"]
        records = screen["results"][trip["case_id"]]["evidence"]["records"]
        assert [next(e["time_s"] for e in r["events"] if e.get("event_kind") == "thermal_limit") for r in records] == [
            90,
            89,
            89,
        ]
        with pytest.raises(ValueError, match="Resolve discovery audit blockers"):
            confirmation.confirm(discovery, "monitor", fixed)
        assert not (fixed / "campaign.yaml").exists()
        return
    assert screen["status"] == "stable_on_selected_cases"
    ledger, audit = confirmation.confirm(discovery, "monitor", fixed)
    assert ledger["counts"]["eligible"] == ledger["counts"]["planned"] == 4
    assert ledger["decision"] == "not_demonstrated"
    assert audit["status"] == "stable_on_selected_cases" and audit["added_trials"] == 0
    # The random draw may overlap an extremum. Its frozen identity includes
    # the output path and runtime digest, so count distinct eligible cases.
    selection = audit["selection"]
    reasons = selection["reasons"]
    expected = min(3, sum(bool(tags) for tags in reasons.values()))
    assert 2 <= expected <= 3
    assert selection["calls"] == 3 * expected
    assert len(selection["unexamined"]) == 4 - expected
    assert sum("random" in reasons[row["case_id"]] for row in selection["selected"]) == 1
    assert audit["selection"]["population"] == 4
    assert ledger["plan"]["source"]["study"]["winner"] in screen["results"]
    for key, row in audit["results"].items():
        records = row["evidence"]["records"]
        assert [r["effective_resolution"]["effective_step_s"] for r in records] == [1, 0.5, 0.25]
        for r in records:
            folder = fixed / "refined" / key / r["label"]
            cfg = json.loads((folder / "effective_config.json").read_text())
            trial = next(t for t in audit["selection"]["selected"] if t["case_id"] == key)
            assert cfg["metadata"]["seed"] == trial["seed"]
            specs = cfg["objects"]["spacecraft"]["specs"]
            assert specs["power"]["initial_soc"] == trial["point"]["objects.spacecraft.specs.power.initial_soc"]
            assert cfg["simulator"]["dt_s"] == 2
            assert specs["power"]["controlled_loads"][0]["thermal_control"]["tick_s"] == 1
    monkeypatch.setattr(SimulationWorkspace, "run", lambda *a: pytest.fail("unexpected solve"))
    assert confirmation.confirm(discovery, "monitor", fixed, verify=True) == (ledger, audit)
    (folder / "spacecraft_resources.json").write_text("{}")
    with pytest.raises(ValueError, match="artifacts changed"):
        confirmation.confirm(discovery, "monitor", fixed, verify=True)

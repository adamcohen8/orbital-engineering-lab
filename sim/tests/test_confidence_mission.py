"""Linked phase regression, negative controls and raw evidence replay."""

from copy import deepcopy

import numpy as np
import pytest

from examples.engineering_confidence import mission
from examples.engineering_confidence import mission_cases as cases
from sim.analysis.confidence import assess, record_case
from sim.analysis.confidence_evidence import read_object
from sim.execution import confidence_phases as phases


def test_matched_launch_to_waypoint(tmp_path, monkeypatch):
    root = tmp_path / "delivery"
    report = mission.study("recovery", root, run=True)
    assert [row["status"] for row in report["cases"]] == [
        "passed",
        "passed",
        "passed",
        "passed",
        "failed",
        "passed",
        "failed",
        "failed",
        "failed",
    ]
    packet = read_object(root / "assessment.json")
    assert [c["status"] for c in packet["checks"]] == ["passed", "passed", "violated"]
    rows = [case["evidence"] for case in packet["cases"]]
    assert len({r["producer"]["review_sha256"] for r in rows}) == 5
    for a, b in zip(rows[:8:2], rows[1:8:2], strict=True):
        assert a["states"] == b["states"]
        assert a["initial_measured_range_m"] == b["initial_measured_range_m"]
        assert a["consumer"] != b["consumer"]
        payload, reference = [np.array(a["states"][k]["state"]["values"]) for k in cases.PAIR]
        separation = np.linalg.norm(payload[:3] - reference[:3])
        assert abs(a["initial_measured_range_m"] - 1000 * separation) > 1e-5
        assert a["measurement_count"] == 181
        assert a["delivery"]["delivery_time_s"] == a["states"]["target"]["selection"]["time_s"]
    assert rows[0]["delivery"]["delivery_time_s"] != rows[4]["delivery"]["delivery_time_s"]
    for row in rows[:8]:
        # Independent inertial difference with the rotating-frame velocity correction.
        chaser, target = [np.array([r[k] for k in phases.COLUMNS]) for r in row["terminal"]]
        delta = chaser - target
        omega = np.cross(target[:3], target[3:]) / (target[:3] @ target[:3])
        assert row["range_km"] == pytest.approx(np.linalg.norm(delta[:3]))
        assert row["speed_m_s"] == pytest.approx(1000 * np.linalg.norm(delta[3:] - np.cross(omega, delta[:3])))
        assert row["fuel_used_kg"] == pytest.approx(188 - row["terminal"][0]["mass_kg"])
    assert rows[-1]["deployed"] == 0 and "consumer" not in rows[-1]
    assert not (root / "trials" / "8").exists()
    assert rows[-1]["metric_availability"]["speed_m_s"]["status"] == "not_evaluated"
    monkeypatch.setattr(phases.subprocess, "run", lambda *a, **kw: pytest.fail("solver invoked during verification"))
    assert mission.study("recovery", root, run=False) == report
    path = root / "trials" / "4" / "recovery" / "scenario.yaml"
    path.write_bytes((root / "trials" / "5" / "recovery" / "scenario.yaml").read_bytes())
    with pytest.raises(ValueError, match="inputs changed"):
        mission.study("recovery", root, run=False)


def test_access_sequence_credits_only_complete_intervals(tmp_path):
    root = tmp_path / "access"
    result = mission.study("contact", root, run=True)
    assert [r["status"] for r in result["cases"]] == ["passed", "failed"]
    packet = read_object(root / "assessment.json")
    for c in packet["cases"]:
        obs = c["evidence"]
        assert obs["states"]["target"]["selection"]["time_s"] == 600
        assert len(obs["samples"]) == 361
        assert obs["access_s"] == sum(
            b["time_s"] - a["time_s"] for a, b in zip(obs["samples"], obs["samples"][1:]) if a["access"]
        )
    plan = root / "plan.json"
    plan.write_text("{}")
    with pytest.raises(ValueError, match="inputs or implementation changed"):
        mission.study("contact", root, run=False)


def test_bad_launch_is_retained_once_per_design(monkeypatch, tmp_path):
    def fail(path, config, *, run):
        path.mkdir(parents=True)
        raise phases.PhaseError("solver stopped")

    monkeypatch.setattr(mission, "phase", fail)
    packet = mission.collect(tmp_path, mission.plan_for("recovery"), run=True)
    assert len(list((tmp_path / "launches").iterdir())) == 5
    assert packet["counts"]["errored"] == 9
    assert all(c["error"] == "solver stopped" for c in packet["cases"])


def test_missing_score_cannot_pass_or_consume_fuel(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(cases, "separation", lambda _: ({"payload": {}}, {"scored": False}))
    obs = cases.recover(SimpleNamespace(receipt={}), tmp_path, 0.02, 2501, run=True)
    assert obs["deployed"] == 1 and "fuel_used_kg" not in obs
    plan = mission.plan_for("recovery")
    packet = assess(plan, [record_case(plan, 0, config_hash=plan["trials"][0]["config_hash"], evidence=obs)])
    assert packet["findings"][0]["status"] == "unknown"
    assert all(r["status"] == "inconclusive" for r in packet["checks"])


def _product(name):
    return dict(
        object_id=name,
        producer_sha256="1" * 64,
        selection=dict(sample_index=1, time_s=5.0),
        specs=dict(mass_kg=188.0),
        state=dict(
            frame="ECI",
            epoch=dict(format="jd", time_system="UTC", value=2460310.75),
            units=["km"] * 3 + ["km/s"] * 3,
            component_order=["x", "y", "z", "vx", "vy", "vz"],
            values=[7000.0, 0.0, 0.0, 0.0, 7.0, 0.0],
        ),
    )


@pytest.mark.parametrize("defect", ["frame", "epoch", "sample", "producer", "alias", "unit", "velocity"])
def test_reject_mixed_or_invalid_products(defect):
    products = {name: _product(name) for name in cases.PAIR}
    b = products["target"]
    if defect == "frame":
        b["state"]["frame"] = "RIC"
    elif defect == "epoch":
        b["state"]["epoch"]["value"] += 1
    elif defect == "sample":
        b["selection"]["sample_index"] += 1
    elif defect == "producer":
        b["producer_sha256"] = "2" * 64
    elif defect == "alias":
        b["object_id"] = "payload"
    elif defect == "unit":
        b["state"]["units"][5] = "m/s"
    else:
        b["state"]["values"][3] = float("nan")
    with pytest.raises(ValueError):
        phases.initialize(cases.recovery(0.02, 2501), products, cases.PAIR)


@pytest.mark.parametrize("field", ["mass_kg", "vel_z_eci_km_s", "pos_x_eci_km", "time_s"])
def test_observed_handoff_must_agree(monkeypatch, tmp_path, field):
    products = {"payload": _product("payload")}
    mapping = {"payload": "chaser"}
    data = phases.initialize(cases.recovery(0.02, 2501), products, mapping)
    r = dict(zip(phases.COLUMNS, products["payload"]["state"]["values"], strict=True))
    r.update(object_id="chaser", time_s=0, mass_kg=188.0)
    monkeypatch.setattr(phases.Phase, "rows", lambda self, q: [deepcopy(r)])
    consumer = phases.Phase(tmp_path, data, {})
    phases.verify_link(consumer, products, mapping)
    r[field] += 1e-6
    with pytest.raises(ValueError, match="Consumer"):
        phases.verify_link(consumer, products, mapping)


def test_recovery_bracket_and_reserved_points(tmp_path):
    root = tmp_path / "search"
    mission.study("boundary", root, run=True)
    packet = read_object(root / "boundary.json")
    (transition,) = [c for c in packet["cells"] if c["transition"]]
    assert transition["stop"] == "width"
    assert transition["bounds"][0] == pytest.approx([1.00075, 1.000875])
    assert set(transition["limiting_requirements"]) == {"range_km", "speed_m_s"}
    assert len(packet["cases"]) == 5
    assert [c["status"] for c in packet["holdouts"]] == ["passed", "failed"]
    assert set(transition["witnesses"]).isdisjoint(c["case_id"] for c in packet["holdouts"])
    # Even a syntactically valid replacement summary must agree with the review state.
    import json

    from sim.analysis.study_lifecycle import _semantic_sha256

    key = _semantic_sha256(cases.launch(1.0))
    path = root / "launches" / key / "run" / "master_run_summary.json"
    summary = read_object(path)
    summary["orbital_delivery"]["velocity_error_m_s"] += 1.0
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="disagree"):
        mission.study("boundary", root, run=False)

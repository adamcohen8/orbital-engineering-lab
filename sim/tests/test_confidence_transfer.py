"""Independent checks of the three transfer examples using retained states."""

import gzip
import inspect
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from examples.engineering_confidence import flight_transfer as flight
from examples.engineering_confidence import od_transfer as od
from examples.engineering_confidence import rendezvous_transfer as rpo
from examples.engineering_confidence.reproduce import fuel_ranking
from examples.engineering_confidence.transfer import study
from sim.analysis.confidence import assess
from sim.config import scenario_config_from_dict
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM


def _read(root, key):
    with gzip.open(root / (key + ".json.gz")) as stream:
        return json.load(stream)


def _flight_check(raw):
    summary = raw["summary"]
    samples = raw["samples"]
    r = np.array([row["position_eci_km"] for row in samples])
    v = np.array([row["velocity_eci_km_s"] for row in samples])
    alt = np.linalg.norm(r, axis=1) - EARTH_RADIUS_KM
    verify = np.array([row["phase"] == "verify" for row in samples])
    # Work backwards from the terminal coast. A preliminary transfer
    # completion can also carry a verify tag before the hybrid turn.
    verify = np.logical_and.accumulate(verify[::-1])[::-1]
    assert np.min(alt[verify]) == pytest.approx(summary["coast_min_km"])
    assert np.max(alt[verify]) == pytest.approx(summary["coast_max_km"])
    assert np.all(abs(alt[verify] - 500) <= 1)
    directions = r[verify] / np.linalg.norm(r[verify], axis=1)[:, None]
    angles = 2 * np.arcsin(np.linalg.norm(np.diff(directions, axis=0), axis=1) / 2)
    assert sum(angles) / math.tau == pytest.approx(summary["verified_revolutions"], abs=1e-9)
    assert sum(angles) >= math.tau
    h = np.cross(r[-1], v[-1])
    assert math.degrees(math.acos(h[2] / np.linalg.norm(h))) == pytest.approx(summary["plane_change_deg"], abs=1e-8)
    assert np.count_nonzero((alt[:-1] < 125) & (alt[1:] >= 125)) == summary["pass_count"]
    mass = np.array([row["mass_kg"] for row in samples])
    assert np.all(np.diff(mass) <= 1e-10)
    assert mass[0] - mass[-1] == pytest.approx(summary["fuel_kg"])
    assert max(max(s["node_temperatures_k"].values()) for s in samples) == pytest.approx(summary["peak_temp_k"])


def test_transfer_examples_use_public_inputs():
    assert "pro_" not in str(rpo.BASE)
    assert od.BASE.name == "od.yaml"
    config = rpo.scenario(Path("outputs/public-transfer-contract"))
    assert config["metadata"]["owner"] == "public"
    assert config["metadata"]["public_surface"] == "public-example"
    assert "validation" not in inspect.getsource(od)


def test_matched_flight_and_frozen_holdouts(tmp_path, monkeypatch):
    # Retain the original coarse-grid counterexample as a real solver regression.
    policy = flight.audit_design()
    policy.update(max_cases=1, max_calls=3)
    policy["ranking"]["gap"] = 0.0
    for level, label, value in zip(
        policy["refinement"]["levels"], ("coarse", "base", "fine"), (2, 1, 0.5), strict=True
    ):
        level.update(label=label, value=value)
    monkeypatch.setattr(flight, "audit_design", lambda: policy)
    root = tmp_path / "flight"
    packet = study("flight", root, run=True)
    assert packet["counts"]["planned"] == 8
    assert [r["status"] for r in packet["checks"]] == ["passed", "passed"]
    for key, case, finding in zip(packet["plan"]["source"]["labels"], packet["cases"], packet["findings"], strict=True):
        if key.endswith("screen"):
            assert case["evidence"]["peak_temp_k"] is None
            assert finding["status"] != "passed"
            assert "recovery" in finding["applicability"]["blocked"]
            continue
        raw = _read(root, key)
        _flight_check(raw)
        assert finding["status"] == ("failed" if key == "nominal-aero-full" else "passed")
        if key == "nominal-aero-full":
            assert raw["summary"]["violations"] == "plane"
    audit = json.loads((root / "audit.json").read_text())
    assert audit["status"] == "blocked"
    assert json.loads((root / "fuel_ranking.json").read_text())["status"] == "blocked"
    result = next(iter(audit["results"].values()))
    assert result["reasons"] == ["metric_outside_tolerance"]
    assert [pair["passed"] for pair in result["evidence"]["pairs"]] == [False, True]
    assert audit["added_trials"] == 0
    assert audit["selection"]["calls"] == 3
    assert audit["selection"]["selected"][0]["config_hash"] == packet["plan"]["trials"][3]["config_hash"]
    assert study("flight", root, run=False)["assessment_sha256"] == packet["assessment_sha256"]
    (root / "fuel_ranking.json").write_text('{"status":"stable_on_tested_levels"}')
    with pytest.raises(ValueError, match="Fuel ranking differs"):
        study("flight", root, run=False)
    raw = _read(root, "nominal-direct-full")
    raw["summary"]["verified_revolutions"] = 0.99
    trial = packet["plan"]["trials"][3]
    models = packet["plan"]["applicability"]["by_config"][trial["config_hash"]]
    partial = flight.extract(raw["config"], raw, models)
    assert partial["recovery"] == partial["mission_feasible"] == 0


def test_flight_ranking_requires_both_matched_refinements():
    policy = flight.audit_design()
    levels = policy["refinement"]["levels"]
    assert [level["value"] for level in levels] == [1, 0.5, 0.25]
    assert policy["max_calls"] == 6 and policy["max_cases"] == 2
    assert policy["ranking"]["gap"] == 30
    from sim.execution.refinement import build_atmospheric_refinement_runner

    report = dict(
        conclusion="inconclusive",
        cases=[],
        numerics=dict(audit_sha256="abc", status="stable_on_selected_cases", calls=6, cases=[]),
    )
    audit = report["numerics"]["cases"]
    for key, config in flight.design().items():
        nominal = key.startswith("nominal-")
        feasible = key in ("nominal-direct-full", "nominal-hybrid-full")
        mass = {"direct": 3.0, "hybrid": 23.0}[config["mode"]] if feasible else 1.0
        report["cases"].append(
            dict(
                label=key,
                config_hash=key,
                role="nominal" if nominal else "holdout",
                status="failed" if key == "nominal-aero-full" else "passed",
                results=[dict(requirement_id="fuel_kg", observed=mass)],
            )
        )
        if feasible:
            build_atmospheric_refinement_runner(policy["refinement"], config)
            audit.append(
                dict(
                    config_hash=key,
                    status="stable",
                    levels=[
                        dict(label=level["label"], metrics=dict(fuel_kg=dict(available=True, units="kg", value=mass)))
                        for level in levels
                    ],
                )
            )
    audit.reverse()
    assert fuel_ranking(report)["winner"] == "nominal-direct-full"
    for field, value in [("status", "blocked"), ("config_hash", "holdout-hybrid-full"), ("levels", [])]:
        changed = deepcopy(report)
        changed["numerics"]["cases"][0][field] = value
        assert fuel_ranking(changed)["status"] == "blocked"
    audit[0]["levels"][2]["metrics"]["fuel_kg"]["value"] += 0.06
    assert fuel_ranking(report)["status"] == "blocked"
    for level in audit[0]["levels"]:
        level["metrics"]["fuel_kg"]["value"] = 3.08
    next(r for r in report["cases"] if r["label"] == "nominal-hybrid-full")["results"][0]["observed"] = 3.08
    assert fuel_ranking(report)["status"] == "blocked"
    audit.pop()
    assert fuel_ranking(report)["status"] == "blocked"


def test_od_fit_prediction_and_leakage(tmp_path):
    root = tmp_path / "od"
    packet = study("od", root, run=True)
    assert [f["status"] for f in packet["findings"]] == ["passed", "failed", "failed"]
    assert packet["findings"][0]["applicability"]["models"]["estimator"]["comparisons"] == dict(
        synthetic_fit="supported", synthetic_holdout="supported"
    )
    for i, key in enumerate(("baseline", "biased", "long")):
        raw = _read(root, key)
        error_m = 1000 * (np.array(raw["prediction"])[:, :3] - np.array(raw["truth"])[:, :3])
        for part, rows in (("fit", error_m[:6]), ("holdout", error_m[6:])):
            rms = math.sqrt(sum(np.dot(e, e) for e in rows) / len(rows))
            assert packet["cases"][i]["evidence"][part + "_rms_m"] == pytest.approx(rms)
    assert [r["status"] for r in packet["findings"][2]["results"]] == ["passed", "passed", "violated"]
    raw = _read(root, "baseline")
    changed = od.execute(raw["config"], tmp_path / "perturbed", holdout_offset_km=0.1)
    assert changed["observations"][6] != raw["observations"][6]
    np.testing.assert_allclose(changed["prediction"], raw["prediction"], atol=1e-10, rtol=0)
    raw["observations"][6]["time_s"] = 300
    with pytest.raises(ValueError, match="split"):
        od.metrics(raw["config"], raw)
    with gzip.open(root / "baseline.json.gz", "wt") as stream:
        json.dump(raw, stream)
    with pytest.raises(ValueError, match="split"):
        study("od", root, run=False)


def _independent_ric(e):
    chaser, target = e["terminal_states"]

    def vectors(row):
        return [
            np.array([row[prefix + a + suffix] for a in "xyz"])
            for prefix, suffix in (("pos_", "_eci_km"), ("vel_", "_eci_km_s"))
        ]

    r, v = vectors(target)
    x, u = vectors(chaser)
    h = np.cross(r, v)
    radial = r / np.linalg.norm(r)
    normal = h / np.linalg.norm(h)
    rotation = np.array([radial, np.cross(normal, radial), normal])
    pos = rotation @ (x - r)
    vel = rotation @ (u - v - np.cross(h / (r @ r), x - r))
    axes = ["radial", "intrack", "crosstrack"]
    np.testing.assert_allclose(
        pos, [e["relative"][prefix + "_" + a + "_km"] for prefix, a in zip("ric", axes, strict=True)], atol=1e-10
    )
    np.testing.assert_allclose(vel, [e["relative"]["v_" + a + "_km_s"] for a in axes], atol=1e-10)
    assert np.linalg.norm(pos) == pytest.approx(e["range_km"])
    assert 1000 * np.linalg.norm(vel) == pytest.approx(e["speed_m_s"])


def test_paired_errors_are_realized(tmp_path, monkeypatch):
    root = tmp_path / "rpo"
    packet = study("rendezvous", root, run=True)
    assert packet["counts"]["planned"] == 8 and packet["counts"]["passed"] == 8
    assert len(packet["checks"]) == 3
    assert all(len(row["candidate_minus_reference"]) == 2 for row in packet["checks"])
    draws = packet["plan"]["trials"]
    along_track = "objects.chaser.initial_state.relative_to_target_ric.state[1]"
    along_velocity = "objects.chaser.initial_state.relative_to_target_ric.state[4]"
    assert draws[0]["sampled_parameters"][along_track] != draws[4]["sampled_parameters"][along_track]
    assert draws[0]["sampled_parameters"][along_velocity] != draws[4]["sampled_parameters"][along_velocity]
    for index in range(4):
        assert draws[index]["sampled_parameters"][along_track] == draws[0]["sampled_parameters"][along_track]
        assert draws[index]["sampled_parameters"][along_velocity] == draws[0]["sampled_parameters"][along_velocity]
    for index in range(4, 8):
        assert draws[index]["sampled_parameters"][along_track] == draws[4]["sampled_parameters"][along_track]
        assert draws[index]["sampled_parameters"][along_velocity] == draws[4]["sampled_parameters"][along_velocity]
    cases = packet["cases"]
    for case in cases:
        _independent_ric(case["evidence"])
    for index in (0, 4):
        base, sensor, lag, both = [c["evidence"] for c in cases[index : index + 4]]
        for a, b in ((base, sensor), (lag, both)):
            assert a["measurements"][0]["range_m"] != b["measurements"][0]["range_m"]
            assert a["requested"][0] != b["requested"][0]
        for a, b in ((base, lag), (sensor, both)):
            assert a["measurements"][0] == b["measurements"][0]
            assert a["requested"][0] == b["requested"][0]
            np.testing.assert_allclose(a["requested"][0], a["applied"][0])
            np.testing.assert_allclose(b["applied"][0], np.array(b["requested"][0]) * (1 - math.exp(-1 / 60)))
    missing = assess(packet["plan"], cases[1:])
    assert all(check["reason"] == "incomplete_pair" for check in missing["checks"])
    assert missing["counts"]["planned"] == 8
    with pytest.raises(ValueError):
        assess(packet["plan"], cases + [deepcopy(cases[0])])
    # Repeat one measurement epoch through a read-only query, preserving the
    # number of observations and the underlying review store.
    with monkeypatch.context() as patch:
        patch.setattr(
            rpo,
            "MEASUREMENTS",
            rpo.MEASUREMENTS.replace(
                "SELECT source_time_ns,",
                "SELECT CASE WHEN source_time_ns=5000000000 THEN 0 ELSE source_time_ns END AS source_time_ns,",
            ),
        )
        with pytest.raises(ValueError, match="duplicate"):
            rpo.extract(root / "campaign/mc_run_0000", {})
    (root / "campaign/mc_checkpoints/iteration_0000.json").write_text("{}")
    with pytest.raises(ValueError, match="Evidence failed replay"):
        study("rendezvous", root, run=False)


@pytest.mark.parametrize("lag", [-1, True, "1", float("nan"), float("inf")])
def test_invalid_lag(tmp_path, lag):
    data = rpo.scenario(tmp_path)
    data["objects"]["chaser"]["flight_software"]["params"][rpo.LAG] = lag
    with pytest.raises(ValueError, match=rpo.LAG):
        scenario_config_from_dict(data)


@pytest.mark.parametrize("field", ["hardware_profile", "translation_mode"])
def test_lag_requires_supported_hardware_and_mode(tmp_path, field):
    data = rpo.scenario(tmp_path)
    section = data["objects"]["chaser"]["flight_software"]
    if field == "hardware_profile":
        section[field] = "hardware.rcs.v1"
    else:
        section["params"][field] = "unsupported"
    with pytest.raises(ValueError, match=rpo.LAG):
        scenario_config_from_dict(data)

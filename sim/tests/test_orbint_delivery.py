"""Delivery-time controls and blinded one-step orbit consistency checks."""

from __future__ import annotations

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint import history, inventory, residual_samples
from sim.orbint.__main__ import main
from sim.orbint.delivery import delivery_packet, select_snapshot, verify_snapshot
from sim.orbint.screen import main as screen_cli
from sim.orbint.screen import screen, screen_samples
from sim.pro_tracking_od.continuous import run_continuous_tracking_od, validate_problem
from sim.review.visualization import inspect_source

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
generate = runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"]


def archive(raw, arrivals, *, independent=True):
    return delivery_packet(raw, available_s=arrivals, model_available_s=0, independent_epochs=independent)


@pytest.fixture(scope="module")
def example():
    raw, arrivals, _ = generate("combined")
    return archive(raw, arrivals)


def test_selection_does_not_reveal_hidden_rows(example, monkeypatch):
    import sim.pro_tracking_od.continuous as continuous

    monkeypatch.setattr(continuous, "validate_problem", lambda *a: pytest.fail("loaded scenario"))
    before = select_snapshot(example, cutoff_s=46800, expected_sha256=example["sha256"])
    assert len(before["data"]["available_s"]) == 76
    assert "pv-43200" not in json.dumps(before)
    assert before["data"]["problem"]["maneuver_control"]["commands"] == []
    altered = deepcopy(example["data"])
    rows = altered["problem"]["measurements"]
    for r in rows:
        if r["time_s"] in (43200, 86400):
            r["vector"][0] += 3
    rows.reverse()
    other = archive(altered["problem"], altered["available_s"])
    assert other["sha256"] != example["sha256"]
    assert select_snapshot(other, cutoff_s=46800) == before
    assert select_snapshot(other, cutoff_s=50400) != select_snapshot(example, cutoff_s=50400)
    with pytest.raises(ValueError, match="digest"):
        select_snapshot(other, cutoff_s=46800, expected_sha256=example["sha256"])


@pytest.mark.parametrize("cutoff", [True, -1, 0, 600, float("inf")])
def test_invalid_or_insufficient_cutoff(example, cutoff):
    with pytest.raises(ValueError):
        select_snapshot(example, cutoff_s=cutoff)


@pytest.mark.parametrize(
    "case", ["absent", "duplicate", "before", "weather", "ephemeris", "command", "identity", "epoch"]
)
def test_unavailable_inputs(example, case):
    data = deepcopy(example["data"])
    problem, arrivals = data["problem"], data["available_s"]
    if case == "absent":
        del arrivals["pv-600"]
    if case == "duplicate":
        problem["measurements"].append(problem["measurements"][0])
    if case == "before":
        arrivals["pv-600"] = 599
    if case == "weather":
        problem["scenario"]["simulator"]["environment"]["weather_file"] = "later"
    if case == "ephemeris":
        problem["scenario"]["simulator"]["environment"]["ephemeris_mode"] = "external"
    if case == "command":
        problem["maneuver_control"]["commands"] = [dict(time_s=600.0)]
    if case == "identity":
        problem["measurements"][0]["object_id"] = "other"
    if case == "epoch":
        problem["measurements"][0]["time_system"] = "TAI"
    with pytest.raises(ValueError):
        archive(problem, arrivals)


def test_cutoff_and_independence_guards(example):
    data = example["data"]
    late = delivery_packet(
        data["problem"], available_s=data["available_s"], model_available_s=4000, independent_epochs=True
    )
    with pytest.raises(ValueError, match="unavailable"):
        select_snapshot(late, cutoff_s=3999)
    assert select_snapshot(late, cutoff_s=4000)["data"]["model_available_s"] == 4000
    packet = select_snapshot(example, cutoff_s=50400)
    packet["data"]["available_s"]["pv-43200"] += 1
    with pytest.raises(ValueError, match="digest"):
        verify_snapshot(packet)
    packet["sha256"] = canonical_digest(packet["data"])
    with pytest.raises(ValueError, match="unavailable"):
        verify_snapshot(packet)
    unknown = archive(data["problem"], data["available_s"], independent=False)
    with pytest.raises(ValueError, match="dependence"):
        screen(select_snapshot(unknown, cutoff_s=6000), gap_s=900)


@pytest.mark.parametrize("case", ["passive", "trims", "density", "combined"])
def test_open_day_controls(case):
    problem, arrivals, key = generate(case)
    packet = select_snapshot(archive(problem, arrivals), cutoff_s=86400)
    report = screen(packet, gap_s=900)
    episodes = report["summary"]["episodes"]
    assert len(report["pairs"]) == 144
    isolated = [r["first_flag_s"] for r in episodes if r["pattern"] == "isolated"]
    assert isolated == [cmd["time_s"] for cmd in key["commands"]]
    consecutive = [[r["previous_sample_s"], r["last_flag_s"]] for r in episodes if r["pattern"] == "consecutive"]
    assert consecutive == key["density_intervals_s"]
    assert "density_intervals_s" not in json.dumps(packet)
    assert (
        packet["data"]["problem"]["scenario"]["objects"]["target"]["initial_state"]["position_eci_km"]
        != key["initial_state"][:3]
    )


def test_gap_ends_at_delivery(example):
    early = screen(select_snapshot(example, cutoff_s=50399), gap_s=900)
    late = screen(select_snapshot(example, cutoff_s=50400), gap_s=900)
    assert early["summary"]["gaps_s"] == [[42600, 45000]]
    assert not late["summary"]["gaps_s"]
    (gap,) = [p for p in early["pairs"] if p["decision"] == "gap"]
    assert gap["score"] is None
    assert not any(r["first_flag_s"] == 43200 for r in early["summary"]["episodes"])
    (pair,) = [p for p in late["pairs"] if p["time_s"] == 43200]
    assert pair["decision"] == "flagged" and pair["inputs_available_s"] == 50400
    view = screen_samples(early)
    assert next(r for r in view["data"]["rows"] if r["decision"] == "gap")["velocity_error_m_s"] is None
    assert inspect_source(view)["example_spec"]["sources"]["arc"]["sha256"] == view["sha256"]


def test_pair_score_includes_both_covariances(example):
    packet = select_snapshot(example, cutoff_s=1200)
    report = screen(packet, gap_s=600)
    data = packet["data"]["problem"]
    rows, _, model, _, _ = validate_problem(data)
    predicted, phi, noise = model.predict(rows[0]["vector"], 0.0, 600.0)
    delta = predicted - rows[1]["vector"]
    joint = phi @ np.asarray(rows[0]["covariance"]) @ phi.T + noise + rows[1]["covariance"]
    assert report["pairs"][0]["score"] == pytest.approx(delta @ np.linalg.solve(joint, delta), rel=1e-10)
    assert report["pairs"][0]["predicted_minus_observed_km_km_s"] == pytest.approx(delta)
    assert screen(packet, gap_s=599)["summary"]["counts"] == {"gap": 2}


def test_bound_delivery_history_and_cli(example, tmp_path, capsys):
    src = tmp_path / "archive.json"
    path = tmp_path / "snapshot.json"
    ledger = tmp_path / "ledger"
    src.write_text(json.dumps(example))
    args = ["select", str(src), "--cutoff-s", "50400"]
    assert main(args) == 0
    packet = json.loads(capsys.readouterr().out)
    path.write_text(json.dumps(packet))
    assert main([*args, "--problem-only"]) == 0
    visible = json.loads(capsys.readouterr().out)
    assert visible == packet["data"]["problem"]
    run_continuous_tracking_od(visible, ledger)
    h = history(ledger, gap_s=900, snapshot=path, snapshot_sha256=packet["sha256"], detail=True)
    assert h["mode"] == "retrospective"
    assert h["delivery"]["cutoff_s"] == 50400
    at = {r["time_s"]: r["inputs_available_s"] for r in h["samples"]}
    assert (at[42600], at[43200], at[45000]) == (42600, 50400, 50400)
    assert h["measurements"][72]["available_s"] == 50400
    assert (
        history(ledger, gap_s=900, snapshot=path, solution="smoothed", detail=True)["samples"][0]["inputs_available_s"]
        == 50400
    )
    assert (
        residual_samples(ledger, component="x_km", gap_s=900, snapshot=path)["data"]["rows"][72]["available_s"] == 50400
    )
    with pytest.raises(ValueError, match="digest"):
        history(ledger, gap_s=900, snapshot=path, snapshot_sha256="0" * 64)
    path.write_text(json.dumps(select_snapshot(example, cutoff_s=46800)))
    with pytest.raises(ValueError, match="match"):
        history(ledger, gap_s=900, snapshot=path)
    with pytest.raises(SystemExit):
        screen_cli([str(path), "--gap-s", "900", "--sha256", packet["sha256"]])
    assert not capsys.readouterr().out


def test_ground_supported_for_delivery_only(tmp_path):
    p = runpy.run_path(str(EXAMPLES / "maneuver_tracking.py"))["maneuver_problem"](fault="quiet")
    p.update(analysis_mode="continuous", fit_through_s=p["closed_through_s"])
    arrivals = {r["measurement_id"]: r["time_s"] for r in p["measurements"]}
    arrivals["B-60"] = 90
    packet = select_snapshot(archive(p, arrivals), cutoff_s=75)
    src = tmp_path / "snapshot.json"
    src.write_text(json.dumps(packet))
    (entry,) = inventory(tmp_path, gap_s=30)["sources"]
    assert "screen" not in entry["route"]
    assert "Cartesian" in entry["screen_limit"]
    with pytest.raises(ValueError, match="Cartesian"):
        screen(packet, gap_s=30)
    run_continuous_tracking_od(packet["data"]["problem"], tmp_path / "ledger")
    row = history(tmp_path / "ledger", detail=True, gap_s=30, start_s=60, end_s=60)
    assert {r["raw"]["measurement_id"] for r in row["measurements"]} == {"A-60", "position-60"}


def test_inventory_preserves_delivery_and_case_scope(tmp_path, example):
    (tmp_path / "archive.json").write_text(json.dumps(example))
    packet = select_snapshot(example, cutoff_s=46800)
    (tmp_path / "visible.json").write_text(json.dumps(packet))
    evaluator, analyst = inventory(tmp_path, gap_s=900)["sources"]
    assert evaluator["kind"] == "delivery_archive" and evaluator["cutoff_s"] is None
    assert evaluator["rows"][72]["available_s"] == 50400
    assert analyst["kind"] == "tracking_snapshot" and analyst["cutoff_s"] == 46800
    assert analyst["packet_sha256"] == packet["sha256"]
    assert analyst["screen_limit"] is None and "screen" in analyst["route"]
    assert analyst["coverage"]["gaps_s"] == [[42600, 45000]]
    assert max(r["available_s"] for r in analyst["rows"]) <= 46800


def test_irregular_history_keeps_truth_off_grid_and_gaps_unscored():
    opts = dict(seed=251, trim_m_s=0.020, density_factor=4)
    raw, arrivals, key = generate("combined", irregular=True, **opts)
    regular, _, regular_key = generate("combined", **opts)
    assert key == regular_key
    assert key["elevated_density_kg_m3"] == 4e-12
    times = [r["time_s"] for r in raw["measurements"]]
    assert len(set(np.diff(times))) > 3
    assert not set(times).intersection(c["time_s"] for c in key["commands"])
    assert times[-1] == regular["measurements"][-1]["time_s"] == 86400
    for cmd in key["commands"]:
        assert np.linalg.norm(cmd["delta_v_eci_km_s"]) * 1000 == pytest.approx(0.020)
    snapshot = select_snapshot(archive(raw, arrivals), cutoff_s=86400)
    assert not snapshot["data"]["problem"]["maneuver_control"]["commands"]
    report = screen(snapshot, gap_s=900)
    assert report["summary"]["gaps_s"] == [[41850, 44550]]
    assert [r["score"] for r in report["pairs"] if r["decision"] == "gap"] == [None]
    assert [(r["previous_sample_s"], r["time_s"]) for r in report["pairs"] if r["decision"] == "flagged"] == [
        (13800, 14550),
        (27300, 28050),  # A density-only interval can give an isolated flag.
        (71700, 72600),
    ]


def test_weak_trims_can_match_a_quiet_screen():
    for case in ("passive", "trims"):
        raw, arrivals, key = generate(case, seed=251, trim_m_s=0.006)
        assert len(key["commands"]) == (3 if case == "trims" else 0)
        snapshot = select_snapshot(archive(raw, arrivals), cutoff_s=86400)
        assert screen(snapshot, gap_s=900)["summary"]["counts"] == {"within": 144}


def test_shared_noise_uses_one_common_draw_without_shrinking_marginal_covariance():
    def samples(seed, **options):
        p, _, _ = generate("passive", seed=seed, irregular=True, **options)
        return np.asarray([r["vector"] for r in p["measurements"]]), p["measurements"][0]["covariance"]

    a, cov = samples(901)
    b, _ = samples(902)
    mix = dict(common_seed=890, shared_fraction=0.85)
    x, xc = samples(901, **mix)
    y, yc = samples(902, **mix)
    assert xc == yc == cov
    np.testing.assert_allclose(x - y, np.sqrt(0.15) * (a - b), atol=2e-12, rtol=0)
    clone, _ = samples(901, common_seed=902, shared_fraction=1)
    np.testing.assert_array_equal(clone, b)


@pytest.mark.parametrize(
    "options",
    [
        {"density_factor": float("nan")},
        {"density_factor": 1},
        {"trim_m_s": -0.1},
        {"common_seed": 170, "shared_fraction": 0.9},
        {"shared_fraction": 0.2},
        {"common_seed": 123},
        {"common_seed": 123, "shared_fraction": 1.1},
    ],
)
def test_invalid_history_controls(options):
    with pytest.raises(ValueError):
        generate("combined", **options)

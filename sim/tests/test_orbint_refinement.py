"""ONP event localization, local information and independent forecast checks."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.discovery import confirm, discover, rank
from sim.orbint.prediction import fit_variant
from sim.orbint.refinement import _parameter_root
from sim.pro_tracking_od.continuous import validate_problem

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
PLAN = json.loads((EXAMPLES / "refinement.json").read_bytes())


def generate(**kwargs):
    return runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"]("trims", seed=510, trim_m_s=0.012, **kwargs)


def snapshot(p, t):
    a = {r["measurement_id"]: r["time_s"] for r in p["measurements"]}
    return select_snapshot(delivery_packet(p, available_s=a, model_available_s=0, independent_epochs=True), cutoff_s=t)


def impulse(search):
    return next(f for f in search["data"]["issued"]["data"]["forecasts"] if f["ids"] == ["impulse"])


@pytest.fixture(scope="module")
def case():
    p, _, key = generate(trim_offset_s=210)
    assert key["commands"][0]["time_s"] == 14610
    early = snapshot(p, 18000)
    assert not early["data"]["problem"]["maneuver_control"]["commands"]
    search = discover(early, PLAN, expected_sha256=early["sha256"])
    ranking = rank(search, snapshot(p, 19800), expected_sha256=search["sha256"])
    result = confirm(search, ranking, snapshot(p, 21600), expected_sha256=ranking["sha256"])
    return p, search, ranking, result


def test_between_sample_discovery(case):
    _, search, ranking, result = case
    profiles = [t for t in search["data"]["search"]["trials"] if t["kind"] == "impulse"]
    assert len(profiles) == 27
    for t in profiles:
        assert t["previous_epoch_s"] < t["at_s"] <= t["first_affected_s"]
        assert t["weighted_sse"] <= t["endpoint_weighted_sse"]
        assert 3 <= t["evaluations"] <= 67
    f = impulse(search)
    assert abs(f["variant"]["at_s"] - 14610) < 90
    u = f["impulse_uncertainty"]
    assert u["interval_s"] == [14400, 15000] and not u["flags"]
    assert u["magnitude_m_s"] == pytest.approx(0.012, abs=0.0006)
    assert 0 < u["time_sigma_s"] < 150
    assert 0 < u["magnitude_sigma_m_s"] < 0.001
    c = np.array(u["covariance"])
    dv = np.array(f["variant"]["delta_v_km_s"])
    unit = dv / np.linalg.norm(dv)
    assert u["time_sigma_s"] == pytest.approx(np.sqrt(c[0, 0]))
    assert u["magnitude_sigma_m_s"] == pytest.approx(1000 * np.sqrt(unit @ c[1:, 1:] @ unit))
    assert np.any(c[0, 1:] != 0)
    assert result["summary"]["confirmed_ids"] == ["impulse"]
    for report, block in [(ranking["data"]["report"], slice(None, 18)), (result["report"], slice(18, None))]:
        score = next(s for s in report["summary"]["evidence"] if s["ids"] == ["impulse"])
        assert score["impulse_uncertainty"] == u
        r = np.ravel([o["vector"] for o in report["observations"]]) - np.ravel(f["predictions"])[block]
        assert score["joint_nis"] == pytest.approx(
            r @ np.linalg.solve(np.array(f["joint_covariance"])[block, block], r)
        )
    increment = np.array(f["joint_covariance"]) - np.array(f["conditional_joint_covariance"])
    assert np.any(increment[:18, 18:] != 0)
    assert np.linalg.eigvalsh(increment).min() > -1e-16


def test_batch_difference_cross_check(case):
    # Independently perturb the initial state and command through the full
    # ONP arc. Fit ten parameters in one batch with the initial-state prior.
    p, search, _, _ = case
    p = snapshot(p, 21600)["data"]["problem"]
    assert max(p["acceleration_spectral_density"]) == 0
    f = impulse(search)
    v = f["variant"]
    center = np.array(p["initial_state"] + [v["at_s"]] + v["delta_v_km_s"])

    def arc(z):
        q = deepcopy(p)
        q["maneuver_control"]["commands"] = [
            dict(id="perturb", origin="inferred", time_s=float(z[6]), delta_v_eci_km_s=z[7:].tolist())
        ]
        model = validate_problem(q)[2]
        state, t = z[:6], 0
        values = []
        for row in p["measurements"]:
            end = row["time_s"]
            state = model.propagate_mean(state, t, end - t)
            values.extend(state)
            t = end
        return np.array(values)

    steps = np.array([2e-4] * 3 + [2e-8] * 3 + [0.25] + [2e-8] * 3)
    design = np.column_stack(
        [(arc(center + e) - arc(center - e)) / (2 * h) for h, e in zip(steps, np.diag(steps), strict=True)]
    )
    noise = block_diag(*(r["covariance"] for r in p["measurements"]))
    n = 6 * 31
    prior = np.linalg.solve(np.linalg.cholesky(p["initial_covariance"]), np.eye(6, 10))
    j = np.vstack([np.linalg.solve(np.linalg.cholesky(noise[:n, :n]), design[:n]), prior])
    scale = np.linalg.norm(j, axis=0)
    root = np.linalg.pinv(j / scale) / scale[:, None]
    projected = design[n:] @ root
    for expected, actual in [
        ((root @ root.T)[6:, 6:], f["impulse_uncertainty"]["covariance"]),
        (noise[n:, n:] + projected @ projected.T, f["joint_covariance"]),
    ]:
        sigma = np.sqrt(expected.diagonal())
        assert np.max(np.abs(expected - actual) / np.outer(sigma, sigma)) < 0.005


def test_hidden_rows_and_pins(case):
    p, search, ranking, _ = case
    other = deepcopy(p)
    other["measurements"][36]["vector"][0] += 0.3
    assert discover(snapshot(other, 18000), PLAN) == search
    assert rank(search, snapshot(other, 19800), expected_sha256=search["sha256"]) == ranking
    result = confirm(search, ranking, snapshot(other, 21600), expected_sha256=ranking["sha256"])
    assert result["summary"]["outcome"] == "no_supported_hypothesis"
    altered = deepcopy(search)
    impulse(altered)["impulse_uncertainty"]["time_sigma_s"] = 0
    with pytest.raises(ValueError, match="digest"):
        rank(altered, snapshot(p, 19800), expected_sha256=search["sha256"])


def test_one_sided_and_process_noise(case):
    p, search, _, _ = case
    q = snapshot(p, 18000)["data"]["problem"]
    q["acceleration_spectral_density"] = [1e-18] * 3
    variant = dict(impulse(search)["variant"], at_s=15000)
    updated = fit_variant(q, variant, [18600, 19200], refine=True)
    fixed = fit_variant(q, variant, [18600, 19200])
    assert "time_sigma_crosses_observation" in updated["impulse_uncertainty"]["flags"]
    assert updated["conditional_joint_covariance"] == fixed["joint_covariance"]
    assert updated["predictions"] == fixed["predictions"]
    assert "impulse_uncertainty" not in fixed
    with pytest.raises(ValueError, match="Zero impulse"):
        fit_variant(q, dict(variant, delta_v_km_s=[0] * 3), [18600], refine=True)


def test_invalid_plans_and_rank(case):
    p, *_ = case
    for value in (None, True, "grid", {}):
        with pytest.raises(ValueError, match="impulse_refinement"):
            discover(snapshot(p, 18000), dict(PLAN, impulse_refinement=value))
    with pytest.raises(ValueError, match="Rank-deficient"):
        _parameter_root(np.ones((6, 4)))
    with pytest.raises(ValueError, match="Unobservable"):
        _parameter_root(np.zeros((6, 4)))
    for offset in (True, 1, 600, -30):
        with pytest.raises(ValueError, match="trim offset"):
            generate(trim_offset_s=offset)

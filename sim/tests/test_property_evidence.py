"""Independent references and failure paths for the physical claim boundary."""

import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.property_dynamics import PropertyArc
from sim.orbint.delivery import _seal
from sim.orbint.force_properties import infer_forces, validate_force_claim

generate = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/force_properties.py"))[
    "generate"
]


@pytest.fixture(scope="module")
def nominal():
    q = generate()
    return q, infer_forces(q)


def test_dense_reference_with_flat_scale(nominal):
    # Direct grid, independent of the nonlinear solve and its analytic bias projection.
    q, receipt = nominal
    n = sum(t <= q["fit_through_s"] for t in q["times_s"])
    m = q["models"][0]["dynamics"]
    times = q["times_s"][:n]
    arc = PropertyArc(m, times)
    y = np.array(q["states"][:n])
    sigma = np.sqrt(q["covariance"][: 6 * n]).reshape(n, 6)

    def score(drag, solar):
        r = y - arc.predict(drag, solar)
        r[:, 0] -= np.average(r[:, 0], weights=1 / sigma[:, 0] ** 2)
        return np.sum((r / sigma) ** 2)

    grid = min((score(d, s), d, s) for d in np.linspace(0.146, 0.1474, 15) for s in np.linspace(0.01, 0.11, 21))
    best = receipt["data"]["models"][0]["starts"][0]
    assert -0.001 <= grid[0] - best["chi2"] < 0.04
    assert abs(grid[1] - best["values"][0]) <= 0.00006
    assert abs(grid[2] - best["values"][1]) <= 0.003
    for mass in np.geomspace(100.0, 1000.0, 11):
        other = PropertyArc(dict(m, mass_kg=mass), times)
        np.testing.assert_allclose(arc.predict(*grid[1:]), other.predict(*grid[1:]), rtol=0.0, atol=1e-11)


def test_replay_verifies_claim_and_rejects_resealed_u3_rewrites(nominal):
    q, receipt = nominal

    def claim(r, name="drag_m2_kg"):
        return validate_force_claim(q, r, expected_sha256=r["sha256"], property_name=name)

    assert claim(receipt)["status"] == "conditional"
    with pytest.raises(ValueError, match="Individual"):
        claim(receipt, "mass_kg")
    for remove in (True, False):
        body = deepcopy(receipt["data"])
        if remove:
            del body["models"][0]["observability"]
        else:
            body["models"][0]["observability"]["row_ids"].pop()
        with pytest.raises(ValueError, match="replay"):
            claim(_seal(body))


def test_conditional_holdout_and_no_leakage(nominal):
    q, receipt = nominal
    original = receipt["data"]
    modified = deepcopy(q)
    cov = np.diag(q["covariance"])
    cov[0, -6] = cov[-6, 0] = 0.4 * cov[0, 0]
    modified["covariance"] = cov.tolist()
    modified["states"][-1][0] += 0.001
    result = infer_forces(modified)["data"]
    for field in ("discovery", "models", "properties", "uncertainty"):
        assert original[field] == result[field]
    bias = original["models"][0]["starts"][0]["values"][2]
    initial_x = q["models"][0]["dynamics"]["initial_state"][0]
    expected = 0.4 * (q["states"][0][0] - initial_x - bias)
    assert result["holdout"][0]["predicted"][-6] - original["holdout"][0]["predicted"][-6] == pytest.approx(
        expected, abs=1e-11
    )
    assert original["holdout"][0]["joint_nis"] != result["holdout"][0]["joint_nis"]


def test_search_budget_numerical_drift_and_boundary():
    q = generate()
    q["max_nfev"] = 1
    assert "exhausted_search" in infer_forces(q)["data"]["properties"]["drag_m2_kg"]["reasons"]
    q = generate()
    q["bounds"]["drag_m2_kg"][1] = 0.14
    assert "parameter_bound" in infer_forces(q)["data"]["properties"]["drag_m2_kg"]["reasons"]
    q = generate()
    q["covariance"] = (np.array(q["covariance"]) * 1e-4).tolist()
    assert "integration_step_sensitive" in infer_forces(q)["data"]["properties"]["drag_m2_kg"]["reasons"]


def test_invalid_covariance_and_unmodeled_drag():
    q = generate()
    q["covariance"][1] = -1.0
    with pytest.raises(ValueError):
        infer_forces(q)
    q = generate()
    q["models"][0]["dynamics"]["drag_frame_model"] = "wind"
    with pytest.raises(ValueError, match="unsupported"):
        infer_forces(q)

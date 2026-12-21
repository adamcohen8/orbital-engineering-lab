"""Public synthetic controls for frozen orbital-geometry comparisons."""

import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.interface import execute
from sim.orbint.structures import compare_structures, fit_structure, library


@pytest.fixture(scope="module")
def study():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/structure_study.py"))


def issue(request):
    return fit_structure(request, canonical_digest(request))


def compare(fit, observations):
    return compare_structures(fit, observations, fit["sha256"], canonical_digest(observations))["data"]


def test_formation_design_does_not_change_on_reveal(study):
    case = study["run"]("formation")
    changed = study["run"]("formation", feedback=True)
    assert changed["fit"] == case["fit"]
    report = case["comparison"]["data"]
    assert report["outcome"] == "ambiguous"
    assert set(report["alternatives"]) == {"circle_ic_positive", "bounded"}
    assert 0 < report["margin_nats"] < 2
    feedback = changed["comparison"]["data"]
    assert feedback["outcome"] == "supported_within_model_set"
    assert feedback["best_adequate"] == "formation_feedback"
    assert not feedback["intent_established"]
    assert not feedback["compatible_geometries"]


@pytest.mark.parametrize("branch,expected", [("L1_N", "supported_within_model_set"), ("L2_S", "ambiguous")])
def test_off_grid_halo_and_free_state_are_compared(study, branch, expected):
    case = study["run"]("cislunar", branch=branch)
    report = case["comparison"]["data"]
    assert report["outcome"] == expected
    assert report["best_tested"] == branch
    assert report["gain_over_free_nats"] > 0
    rows = {m["id"]: m for m in case["fit"]["data"]["models"]}
    assert len(rows["free"]["initial_state"]) == 6
    model = rows[branch]
    assert model["member"]["data"]["z_offset_km"] == pytest.approx(32, abs=0.5)
    assert model["phase_cycles"] == pytest.approx(0.17, abs=0.00001)
    assert model["phase_sigma_s"] > 0
    assert not model["at_member_bound"]
    assert len(model["residuals"]) == 12
    assert not report["intent_established"]


def test_model_failure_is_not_physical_rejection(study, monkeypatch):
    from sim.estimation import structure_fits

    request, obs = study["example"]("cislunar")

    def unavailable(*args):
        raise ValueError("failed section")

    monkeypatch.setattr(structure_fits, "correct_member", unavailable)
    fit = issue(request)
    assert fit["data"]["status"] == "review_required"
    assert compare_structures(fit, obs, fit["sha256"], canonical_digest(obs))["status"] == "review_required"


def test_phase_wrap_and_epoch_shift():
    from sim.estimation.structure_fits import _phase

    def sample(t):
        return np.stack([np.cos(t), np.sin(t)], axis=1)

    t = np.arange(10)
    period = 2 * np.pi
    for offset in (0.0, 0.999, 1.999):
        score, phase = _phase(sample, period, t, sample(t + offset * period), lambda x: x)[0]
        assert score < 1e-12
        assert abs((phase - offset + 0.5) % 1 - 0.5) < 1e-7


def test_bad_forecast_retained_without_support(study):
    request, obs = study["example"]("formation")
    fit = issue(request)
    obs["rows"][0]["state"][0] += 50
    result = compare(fit, obs)
    assert result["outcome"] == "no_supported_hypothesis"
    assert result["best_adequate"] is None
    assert result["best_tested"] and not result["alternatives"]


def test_signed_gain_when_drifting(study):
    from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics

    request, obs = study["example"]("formation")
    request["settings"]["policy"] = None
    dynamics = RelativeLinearDynamics.hcw(0.001, numeric_backend="python")
    for row in request["discovery"]["rows"] + obs["rows"]:
        row["state"] = (row["state"] + dynamics.propagate([0, 0, 0, 0, 0.0001, 0], row["time_s"])).tolist()
    result = compare(issue(request), obs)
    assert result["gain_over_free_nats"] < 0
    assert result["outcome"] == "free_state_preferred"


@pytest.mark.parametrize(
    "field,value",
    [
        ("objects", ["deputy", "chief"]),
        ("frame", "EME2000"),
        ("units", ["m", "m/s"]),
        ("epoch_utc", "2025-01-02T00:00:00Z"),
    ],
)
def test_confirmation_binds_reference(study, field, value):
    request, obs = study["example"]("formation")
    obs[field] = value
    with pytest.raises(ValueError, match="Changed"):
        compare(issue(request), obs)


def test_pins_availability_and_mask(study):
    request, obs = study["example"]("formation")
    fit = issue(request)
    with pytest.raises(ValueError):
        compare_structures(fit, obs, "a" * 64, canonical_digest(obs))
    with pytest.raises(ValueError):
        compare_structures(fit, obs, fit["sha256"], "a" * 64)
    with pytest.raises(ValueError):
        fit_structure(request, "a" * 64)
    lost = deepcopy(obs)
    lost["rows"].pop()
    with pytest.raises(ValueError, match="scheduled"):
        compare(fit, lost)
    obs["rows"][0]["id"] = "pv-0"
    with pytest.raises(ValueError, match="independent"):
        compare(fit, obs)
    request["discovery"]["rows"][0]["available_s"] = request["cutoff_s"] + 1
    with pytest.raises(ValueError, match="available"):
        issue(request)


def test_within_arc_errors_and_degenerate_pv(study):
    request, obs = study["example"]("formation")
    fit = issue(request)
    original = compare(fit, obs)
    count = len(obs["rows"])
    matrix = np.kron(0.7 * np.eye(count) + 0.3, obs["rows"][0]["covariance"])
    obs["joint_covariance"] = matrix.tolist()
    assert original["margin_nats"] != compare(fit, obs)["margin_nats"]
    obs["joint_covariance"][0][0] *= 2
    with pytest.raises(ValueError, match="disagree"):
        compare(fit, obs)
    request["discovery"]["rows"][0]["covariance"][0][0] = 0
    with pytest.raises(ValueError, match="positive definite"):
        issue(request)


def test_duplicate_branch_and_unsupported_reference(study):
    request, _ = study["example"]("cislunar")
    request["settings"]["branches"] = ["L1_N", "L1_N"]
    with pytest.raises(ValueError, match="distinct"):
        issue(request)
    assert library("cislunar", "earth")["status"] == "unsupported"
    assert not execute("correct_halo", inputs={"branch": "L1_N"}, read_only=True)["ok"]


def test_joint_arc_projection_keeps_cross_epoch_errors():
    from sim.estimation.formation_arcs import inspect_joint_arcs
    from sim.orbint.structures import project_formation_arc

    request = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/formation_arcs.py"))[
        "request"
    ]()
    first, second = inspect_joint_arcs(request)["rows"]
    arc = project_formation_arc(request, canonical_digest(request))["data"]["arc"]
    p = np.array(arc["joint_covariance"])
    f = np.array(request["arcs"][1]["boundary"]["transition"])
    expected = (
        second["relative"]["jacobian"] @ f @ first["joint_covariance"] @ np.array(first["relative"]["jacobian"]).T
    )
    np.testing.assert_allclose(p[6:, :6], expected, atol=1e-14)
    assert np.linalg.norm(expected) > 0
    request["arcs"][1]["boundary"]["cross"] = np.zeros((12, 12)).tolist()
    with pytest.raises(ValueError, match="independent"):
        project_formation_arc(request, canonical_digest(request))
    request["cutoff_s"] = -1.0
    request["arcs"][1]["id"] = request["arcs"][0]["id"]
    with pytest.raises(ValueError, match="unique"):
        inspect_joint_arcs(request)


def test_checked_member_and_bounded_continuation():
    member = execute("correct_halo", inputs={"branch": "L1_N"}, full=True)["result"]
    verified = execute("verify_halo", inputs=dict(member=member, expected_sha256=member["sha256"]), full=True)
    assert verified["ok"], verified
    assert not execute("verify_halo", inputs=dict(member=member, expected_sha256="f" * 64))["ok"]
    family = execute("continue_halo", inputs=dict(branch="L1_N", offsets_km=[0, 2]), full=True)
    assert family["result"]["data"]["accepted_count"] == 2
    assert not execute("continue_halo", inputs=dict(branch="L1_N", offsets_km=[0] * 129))["ok"]


def test_frozen_member_grid_keeps_one_free_state(study):
    from sim.estimation.structure_fits import fixed_member_id

    request, obs = study["example"]("cislunar")
    settings = dict(branches=[], refine_member=False, members=[dict(branch="L1_N", z_offset_km=k) for k in [0, 32]])
    request["settings"] = settings
    fit = issue(request)
    assert len(fit["data"]["models"]) == 3
    assert compare(fit, obs)["best_tested"] == fixed_member_id("L1_N", 32)
    settings["members"].append(dict(branch="L1_N", z_offset_km=-0.0))
    with pytest.raises(ValueError, match="Duplicate"):
        issue(request)


@pytest.mark.parametrize(
    "branch,offset,phase,seed", [("L1_N", 45.0, 0.99, 170700), ("L1_S", -29.0, 0.18, 170701)]
)
def test_long_free_fit_remains_a_competitive_control(branch, offset, phase, seed):
    from sim.estimation.periodic_orbits import correct_member, trajectory
    from sim.estimation.structure_fits import fit_halos

    member = correct_member(branch, z_offset_km=offset)
    period = member["data"]["period_s"]
    epochs = np.arange(81) * period / 40
    pv = trajectory(member)(epochs + phase * period)
    sigma = np.array([0.3] * 3 + [3e-6] * 3)
    obs = pv + np.random.default_rng(seed).normal(size=pv.shape) * sigma
    noise = np.diag(np.tile(sigma**2, len(epochs)))
    future = epochs[-1] + np.array([30000.0, 60000.0])
    free = fit_halos(epochs, obs, noise, future, [branch], False)[0]
    assert free["status"] == "fitted"
    # A feasible state is known. A local solver exit alone cannot justify
    # a free-model penalty larger than the noise at this state.
    assert free["fit_nis"] <= np.sum(((obs - pv) / sigma) ** 2) + 0.1


@pytest.mark.parametrize("converged,rank,status", [(False, 6, "failed"), (True, 5, "unobservable")])
def test_free_solver_does_not_confuse_numerical_failure_with_lost_rank(monkeypatch, converged, rank, status):
    from types import SimpleNamespace

    from sim.estimation import structure_fits

    def solve(*args):
        return SimpleNamespace(jac=np.eye(18, 6) * (np.arange(6) < rank), success=converged, nfev=24)

    monkeypatch.setattr(structure_fits, "_solve_free_arc", solve)
    result = structure_fits._fit_free_halo_control(np.arange(3), np.zeros((3, 6)), np.eye(18), np.array([3]))
    assert result["status"] == status
    assert result["fit_trace"][-1]["rank"] == rank
    assert "predictions" not in result

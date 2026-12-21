"""Independent scalar ONP controls for the native formation search path."""

from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.earth_reference import EARTH_MU_KM3_S2 as MU
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.relative_od_integrated import generate_nonlinear_relative_truth
from sim.orbint import structure_search as search
from sim.orbint.structures import compare_structures, fit_structure
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci


@lru_cache
def _truth(force, drift, maneuver):
    # Rotate both inertial velocity and position through the same angle.
    # The two orbital energies are identical until drift or a burn is introduced.
    chief = np.array([6900.0, 0.0, 0.0, 0.0, 3.0, 7.0])
    angle = 0.024
    c, s = np.cos(angle), np.sin(angle)
    deputy = (chief.reshape(2, 3) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])).ravel()
    deputy[5] += drift
    prop = OrbitPropagator(
        integrator="rk4",
        numeric_backend="python",
        acceleration_mode="off",
        plugins=[j2_plugin] if force == "j2" else [],
    )
    times = np.arange(0.0, 3601.0, 300.0)
    times[1:3] = [150.0, 300.0]
    # Chief starts on the equator where the normal J2 acceleration is zero.
    trajectory = generate_nonlinear_relative_truth(
        times_s=times,
        chief_initial_state_eci_km_s=chief,
        initial_relative_state_ric=eci_relative_to_ric_rect(deputy, chief, numeric_backend="python"),
        propagator=prop,
        integration_substep_s=5.0,
        maneuver_index=10 if maneuver else None,
        maneuver_delta_v_ric_m_s=[0.0, 1.0, 0.0] if maneuver else None,
    )
    return (
        chief,
        times,
        [
            eci_relative_to_ric_rect(d, a, numeric_backend="python").tolist()
            for d, a in zip(trajectory.deputy_states_eci_km_s, trajectory.chief_states_eci_km_s, strict=True)
        ],
    )


def case(force="j2", drift=0.0, maneuver=False):
    chief, times, states = _truth(force, drift, maneuver)
    sigma = np.array([0.001] * 3 + [0.00001] * 3)
    rows = [
        dict(
            id=f"obs-{i}", time_s=float(t), available_s=float(t), state=x.copy(), covariance=np.diag(sigma**2).tolist()
        )
        for i, (t, x) in enumerate(zip(times, states, strict=True))
    ]

    def arc(subset):
        return dict(
            epoch_utc="2025-01-01T00:00:00Z",
            objects=["chief", "deputy"],
            frame="RIC",
            units=["km", "km/s"],
            rows=subset,
        )

    request = dict(
        schema="oel.orbint.structure_request.v1",
        domain="formation",
        discovery=arc(rows[:7]),
        cutoff_s=1800.0,
        future_s=times[7:].tolist(),
        min_margin_nats=2.0,
        min_upper_tail=0.001,
        settings=dict(
            mean_motion_rad_s=float(np.sqrt(MU / 6900**3)),
            policy=None,
            onp=dict(force_model=force, integration_substep_s=10.0, chief_initial_state_eci_km_s=chief.tolist()),
        ),
    )
    return request, arc(rows[7:10]), arc(rows[10:])


def plan(request, mode):
    families = ["free", "bounded", "circle_ic_positive"]
    raw = dict(
        schema=search.REQUEST,
        domain="formation",
        mode=mode,
        control_ids=["free"],
        candidates=[dict(id=f, family=f, control=f == "free") for f in families] if mode == "targeted" else None,
        grid=None if mode == "targeted" else dict(families=families, feedback_policy=None),
        budget=dict(max_candidates=3, max_fit_evaluations=1, reserve_confirmation=1),
        selection_times_s=request["future_s"][:3],
        confirmation_times_s=request["future_s"][3:],
    )
    return search.compile_structure_search(raw, canonical_digest(raw))


def issue(request, mode):
    p = plan(request, mode)
    return search.issue_structure_search(p, p["sha256"], request, canonical_digest(request))


def score(packet, selection, confirmation):
    rank = search.rank_structure_search(packet, packet["sha256"], selection, canonical_digest(selection))
    return search.confirm_structure_search(
        packet, rank, packet["sha256"], rank["sha256"], confirmation, canonical_digest(confirmation)
    )["data"]


@pytest.mark.parametrize("force", ["two_body", "j2"])
def test_equal_energy_large_separation_and_joint_covariance(force):
    request, selection, confirmation = case(force)
    discovery = request["discovery"]
    variance = np.array(discovery["rows"][0]["covariance"])
    discovery["joint_covariance"] = np.kron(0.8 * np.eye(7) + 0.2, variance).tolist()
    fit = fit_structure(request, canonical_digest(request))
    assert fit["data"]["library"]["propagation"] == "ONP"
    assert fit["data"]["status"] == "issued"
    free, _, _, bounded, *_ = fit["data"]["models"]
    truth = [row["state"] for row in selection["rows"] + confirmation["rows"]]
    for row, dim in [(free, 6), (bounded, 5)]:
        assert row["rank"] == dim
        np.testing.assert_allclose(row["predictions"], truth, atol=2e-6, rtol=0)
        p = np.array(row["prediction_covariance"])
        assert p.shape == (36, 36) and np.linalg.norm(p[:6, -6:]) > 0
        assert np.linalg.eigvalsh(p).min() > -1e-16
        assert np.linalg.matrix_rank(p, tol=1e-16) == dim
        residual = np.ravel(row["residuals"])
        assert row["fit_nis"] == pytest.approx(residual @ np.linalg.solve(discovery["joint_covariance"], residual))
    chief = np.array(request["settings"]["onp"]["chief_initial_state_eci_km_s"])
    deputy = ric_rect_state_to_eci(bounded["initial_state"], chief[:3], chief[3:], numeric_backend="python")

    def energy(x):
        return 0.5 * x[3:] @ x[3:] - MU / np.linalg.norm(x[:3])

    assert abs(energy(deputy) - energy(chief)) < 1e-11
    # A perfect discovery fit alone cannot distinguish a nested control.
    observed = dict(selection, rows=selection["rows"] + confirmation["rows"])
    packet = compare_structures(fit, observed, fit["sha256"], canonical_digest(observed))
    report = packet["data"]
    assert report["outcome"] == "ambiguous"
    assert "bounded" in report["compatible_geometries"]
    assert not report["intent_established"]
    from sim.orbint.structure_bundle import package_structure_bundle, replay_structure_bundle

    bundle = package_structure_bundle(fit["data"]["library"], fit, packet, observations=observed)
    assert replay_structure_bundle(bundle, expected_sha256=bundle["sha256"])["scientific_replay"] == "same_engine"


@pytest.mark.parametrize("mode", ["targeted", "exhaustive"])
def test_constrained_positive_and_force_mismatch(mode):
    request, selection, confirmation = case()
    request["discovery"]["rows"] = request["discovery"]["rows"][:3]
    request["cutoff_s"] = 300.0
    result = score(issue(request, mode), selection, confirmation)
    assert result["confirmed_ids"] == ["bounded"]
    request["settings"]["onp"]["force_model"] = "two_body"
    miss = score(issue(request, mode), selection, confirmation)
    assert miss["outcome"] == "no_supported_hypothesis"


@pytest.mark.parametrize("mode", ["targeted", "exhaustive"])
def test_unrestricted_control_and_unmodeled_burn(mode, monkeypatch):
    request, selection, confirmation = case(drift=0.002)
    packet = issue(request, mode)
    data = packet["data"]
    assert data["status"] == "issued"
    assert data["counts"]["fit_calls"] == 1
    assert (
        data["fit"]["data"]["models"][0]["initial_state"]
        == data["confirmation_fit"]["data"]["models"][0]["initial_state"]
    )
    monkeypatch.setattr(search, "_fit_owner", lambda *_: pytest.fail("refit on reveal"))
    result = score(packet, selection, confirmation)
    assert result["confirmed_ids"] == ["free"]
    _, _, burn = case(drift=0.002, maneuver=True)
    rejected = score(packet, selection, burn)
    assert rejected["outcome"] == "no_supported_hypothesis"
    assert rejected["selection"] == result["selection"]
    assert not rejected["confirmed_ids"]
    shifted = deepcopy(confirmation)
    shifted["rows"][0]["time_s"] += 1
    with pytest.raises(ValueError, match="frozen confirmation"):
        score(packet, selection, shifted)


@pytest.mark.parametrize(
    "change",
    [
        {"force_model": "sgp4"},
        {"integration_substep_s": False},
        {"integration_substep_s": 1e-10},
        {"integration_substep_s": 31},
        {"chief_initial_state_eci_km_s": [6900, 0, 0, 1, 0, 0]},
        {"chief_initial_state_eci_km_s": [7000, 0, 0, 0, 7, 0]},
        {"future_chief": []},
        {"chief_initial_state_eci_km_s": [6900, 0, 0, 0, 1, 0]},
        {"chief_initial_state_eci_km_s": [6900, False, 0, 0, 3, 7]},
    ],
)
def test_invalid_or_changed_physics(change):
    request, *_ = case()
    pin = canonical_digest(request)
    request["settings"]["onp"].update(change)
    with pytest.raises(ValueError, match="Changed discovery"):
        fit_structure(request, pin)
    with pytest.raises(ValueError):
        fit_structure(request, canonical_digest(request))


def test_feedback_and_failed_solver(monkeypatch):
    from sim.estimation import formation_onp

    request, selection, confirmation = case()
    request["settings"]["policy"] = {}
    with pytest.raises(ValueError, match="passive"):
        fit_structure(request, canonical_digest(request))
    request["settings"]["policy"] = None
    solve = formation_onp.least_squares
    monkeypatch.setattr(formation_onp, "least_squares", lambda *a, **kw: solve(*a, **dict(kw, max_nfev=1)))
    packet = issue(request, "targeted")
    assert packet["data"]["status"] == "review_required"
    rank = search.rank_structure_search(packet, packet["sha256"], selection, canonical_digest(selection))
    assert rank["data"]["status"] == "review_required"

    held = score(packet, selection, confirmation)
    assert held["status"] == "review_required"
    assert "outcome" not in held


def test_missing_native_kernel_holds_comparison(monkeypatch):
    from sim.estimation import formation_onp

    request, selection, confirmation = case()
    monkeypatch.setattr(formation_onp, "try_orbit_trial_batch", lambda *_: None)
    packet = issue(request, "targeted")
    assert packet["data"]["status"] == "review_required"
    for row in packet["data"]["fit"]["data"]["models"]:
        assert row["status"] == "failed"
        assert "native RK4" in row["reason"]
        assert "predictions" not in row
    assert score(packet, selection, confirmation)["status"] == "review_required"


def test_unobservable_control_blocks_selection(monkeypatch):
    from sim.estimation import formation_onp

    request, selection, confirmation = case()
    solve = formation_onp.least_squares

    def drop_direction(*args, **kwargs):
        result = solve(*args, **kwargs)
        if result.jac.shape[1] == 6:
            result.jac[:, 0] = 0.0
        return result

    monkeypatch.setattr(formation_onp, "least_squares", drop_direction)
    packet = issue(request, "exhaustive")
    models = {row["id"]: row for row in packet["data"]["fit"]["data"]["models"]}
    assert models["free"]["status"] == "unobservable"
    assert models["bounded"]["status"] == "fitted"
    assert score(packet, selection, confirmation)["status"] == "review_required"

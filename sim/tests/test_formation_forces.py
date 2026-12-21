"""Configurable ONP forces exercised through the formation observation and search contracts."""

from copy import deepcopy

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    drag_plugin,
    j2_plugin,
    j3_plugin,
    j4_plugin,
    spherical_harmonics_plugin,
    srp_plugin,
    third_body_moon_plugin,
    third_body_sun_plugin,
)
from sim.earth_reference import EARTH_MU_KM3_S2 as MU
from sim.estimation.augmented_dynamics import canonical_digest as pin
from sim.estimation.formation_forces import bind_formation_acceleration, configured_pair
from sim.orbint import structure_search as search
from sim.orbint.interface import execute
from sim.orbint.structure_bundle import package_structure_bundle, replay_structure_bundle
from sim.orbint.structures import compare_structures, fit_structure
from sim.tests.test_formation_onp import case, score
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci

CHIEF = [6900.0, 0.0, 0.0, 0.0, 3.0, 7.0]
EPOCH = "2025-01-01T00:00:00Z"
JD = 2460676.5
FULL = dict(
    orbit=dict(j2=True, j3=True, j4=True, drag=True, srp=True, third_body_sun=True, third_body_moon=True),
    environment=dict(ephemeris_mode="analytic_enhanced", density_kg_m3=1.0e-11, srp_shadow_model="none"),
    chief=dict(mass_kg=400.0, cd=2.0, cr=1.2, drag_area_m2=2.0, srp_area_m2=4.0),
    deputy=dict(mass_kg=100.0, cd=2.4, cr=1.4, drag_area_m2=6.0, srp_area_m2=9.0),
)


def paired_data():
    """Generate the two inertial histories through the scalar reference implementation."""
    req, sel, hold = case(drift=0.002)
    rows = req["discovery"]["rows"] + sel["rows"] + hold["rows"]
    a = np.array(CHIEF)
    b = ric_rect_state_to_eci(rows[0]["state"], a[:3], a[3:], numeric_backend="python")
    prop = OrbitPropagator(
        integrator="rk4",
        numeric_backend="python",
        acceleration_mode="off",
        plugins=[
            j2_plugin,
            j3_plugin,
            j4_plugin,
            drag_plugin,
            srp_plugin,
            third_body_sun_plugin,
            third_body_moon_plugin,
        ],
    )
    env = dict(jd_utc_start=JD, density_kg_m3=1.0e-11, ephemeris_mode="analytic_enhanced", srp_shadow_model="none")
    t = 0.0
    for row in rows:
        while t < row["time_s"]:
            a = prop.propagate(
                a,
                5.0,
                t,
                np.zeros(3),
                dict(env, drag_area_m2=2.0, srp_area_m2=4.0),
                OrbitContext(MU, 400.0, 1.0, 2.0, 1.2),
            )
            b = prop.propagate(
                b,
                5.0,
                t,
                np.zeros(3),
                dict(env, drag_area_m2=6.0, srp_area_m2=9.0),
                OrbitContext(MU, 100.0, 1.0, 2.4, 1.4),
            )
            t += 5.0
        row["state"] = eci_relative_to_ric_rect(b, a, numeric_backend="python").tolist()
    req["settings"]["onp"]["force_model"] = deepcopy(FULL)
    return req, sel, hold


def raw_plan(req, mode, forces):
    return dict(
        schema=search.REQUEST,
        domain="formation",
        mode=mode,
        force_models=forces,
        control_ids=["free"],
        candidates=[dict(id=f, family=f) for f in ["free", "bounded"]] if mode == "targeted" else None,
        grid=dict(families=["free", "bounded"], feedback_policy=None) if mode == "exhaustive" else None,
        selection_times_s=req["future_s"][:3],
        confirmation_times_s=req["future_s"][3:],
        budget=dict(max_candidates=4, max_fit_evaluations=2, reserve_confirmation=1),
    )


@pytest.fixture(scope="module")
def reference():
    return paired_data()


def test_scalar_truth_configured_fit_and_portable_replay(reference):
    req, sel, hold = deepcopy(reference)
    action = execute("fit_structure", inputs=dict(request=req, expected_sha256=pin(req)), full=True)
    assert action["ok"] and action["status"] == "issued", action
    fit = action["result"]
    lib = fit["data"]["library"]
    assert lib["force_sha256"] == pin(FULL)
    model = fit["data"]["models"][0]
    obs = dict(sel, rows=sel["rows"] + hold["rows"])
    truth = np.array([r["state"] for r in obs["rows"]])
    np.testing.assert_allclose(model["predictions"], truth, atol=3e-6, rtol=0)
    assert np.linalg.norm(np.array(model["prediction_covariance"])[:6, -6:]) > 0
    comparison = compare_structures(fit, obs, fit["sha256"], pin(obs))
    assert comparison["data"]["outcome"] == "free_state_preferred"
    bundle = package_structure_bundle(lib, fit, comparison, observations=obs)
    assert replay_structure_bundle(bundle, expected_sha256=bundle["sha256"])["scientific_replay"] == "same_engine"
    old = pin(req)
    req["settings"]["onp"]["force_model"]["deputy"]["mass_kg"] += 1
    with pytest.raises(ValueError, match="Changed discovery"):
        fit_structure(req, old)


@pytest.mark.parametrize("mode", ["targeted", "exhaustive"])
def test_force_cross_product_and_matched_free_controls(mode, reference):
    req, sel, hold = deepcopy(reference)
    forces = {"joint": req["settings"]["onp"].pop("force_model"), "baseline": "j2"}
    raw = raw_plan(req, mode, forces)
    plan = search.compile_structure_search(raw, pin(raw))
    assert plan["data"]["counts"]["fit_evaluations"] == 2
    assert plan["data"]["controls"] == ["baseline/free", "joint/free"]
    packet = search.issue_structure_search(plan, plan["sha256"], req, pin(req))
    assert packet["data"]["counts"]["models"] == 4
    result = score(packet, sel, hold)
    assert result["confirmed_ids"] == ["joint/free"]
    for arc in [result["selection"], result["confirmation"]]:
        assert arc["outcome"] == "free_state_preferred"
        scores = {s["id"]: s for s in arc["scores"]}
        for s in scores.values():
            control = scores[s["matched_control"]]
            assert control["force_id"] == s["force_id"] and control["geometry"] == "free"
            assert s["gain_over_matched_free_nats"] == s["log_score"] - control["log_score"]
    assert "joint/free" not in result["confirmation"]["compatible_geometries"]
    plan["data"]["force_models"]["joint"]["chief"]["mass_kg"] = 1
    with pytest.raises(ValueError, match="digest"):
        search.issue_structure_search(plan, plan["sha256"], req, pin(req))


def test_budget_alias_and_plan_override():
    req, *_ = case()
    raw = raw_plan(req, "targeted", {"one": "j2", "two": "two_body"})
    plan = search.compile_structure_search(raw, pin(raw))
    with pytest.raises(ValueError):
        search.issue_structure_search(plan, plan["sha256"], req, pin(req))
    for key in ("max_fit_evaluations", "max_candidates"):
        small = deepcopy(raw)
        small["budget"][key] -= 1
        plan = search.compile_structure_search(small, pin(small))
        assert plan["data"]["status"] == "budget_exhausted"
        assert search.issue_structure_search(plan, plan["sha256"], req, pin(req))["data"]["status"] == "review_required"
    raw["force_models"]["two"] = {"orbit": {"j2": True}}
    with pytest.raises(ValueError, match="Duplicate"):
        search.compile_structure_search(raw, pin(raw))


def test_known_burn_and_impulse_split_off_sample_and_on_sample():
    burn = {"start_s": 3.0, "end_s": 12.0, "acceleration_eci_km_s2": [0.0, 1e-5, 0.0]}
    impulse = {"time_s": 15.0, "delta_v_km_s": [0.001, 0.0, 0.0]}
    times = np.array([0.0, 10.0, 15.0, 20.0])
    model = dict(orbit={}, deputy=dict(impulses=[impulse], burns=[burn]))
    a, b = configured_pair(model, EPOCH, ["a", "b"], 10.0, times)
    baseline = a.trajectory(np.array(CHIEF), times)
    x = np.array(CHIEF)
    prop = OrbitPropagator(integrator="rk4", numeric_backend="python")
    expected = [x]
    for t, dt, cmd in [(0, 3, False), (3, 7, True), (10, 2, True), (12, 3, False), (15, 5, False)]:
        x = prop.propagate(
            x, dt, t, np.array(burn["acceleration_eci_km_s2"]) if cmd else np.zeros(3), {}, OrbitContext(MU, 1.0)
        )
        if t + dt == 15:
            x[3:] += impulse["delta_v_km_s"]
        if t + dt in times:
            expected.append(x.copy())
    result = b.trajectory(np.array(CHIEF), times)
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)
    assert np.linalg.norm(result[-1] - baseline[-1]) > 0.001


def test_epoch_and_harmonic_frame_match_scalar():
    terms = [dict(n=2, m=0, c_nm=-4.84e-4, normalized=True), dict(n=2, m=2, c_nm=2.4e-6, s_nm=-1.4e-6, normalized=True)]
    frames = dict(model="iau76_80_eop", dut1_s=0.02, xp_arcsec=0.07, yp_arcsec=0.13, dat_s=37.0)
    model = dict(orbit=dict(spherical_harmonics=dict(enabled=True, terms=terms)), frames=frames)
    times = np.array([0.0, 7.0, 17.0, 26.0])
    a, b = configured_pair(model, EPOCH, ["a", "b"], 10.0, times)
    prop = OrbitPropagator(integrator="rk4", numeric_backend="python", plugins=[spherical_harmonics_plugin])
    env = dict(jd_utc_start=JD, spherical_harmonics_terms=terms, spherical_harmonics_frame_model="hpop_like", **frames)
    expected = [np.array(CHIEF)]
    for t, dt in zip(times, np.diff(times)):
        expected.append(prop.propagate(expected[-1], dt, t, np.zeros(3), env, OrbitContext(MU, 1.0)))
    result = b.trajectory(np.array(CHIEF), times)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)
    other, _ = configured_pair(model, "2025-01-01T06:00:00Z", ["a", "b"], 10.0, times)
    assert np.linalg.norm(result - other.trajectory(np.array(CHIEF), times)) > 1e-7


def test_scoped_trusted_force_and_no_implicit_execution():
    times = np.array([0.0, 10.0, 20.0])
    digest = "a" * 64
    model = dict(orbit={}, deputy=dict(custom_force_sha256=digest))
    stamps = []

    def force(state, jd, context):
        assert context.object_id == "b"
        stamps.append(jd)
        return [1.0e-6, 0.0, 0.0]

    with bind_formation_acceleration(digest, force):
        a, b = configured_pair(model, EPOCH, ["a", "b"], 10.0, times)
        assert np.linalg.norm(b.trajectory(np.array(CHIEF), times) - a.trajectory(np.array(CHIEF), times)) > 1e-4
        assert min(stamps) == JD and max(stamps) == JD + 20.0 / 86400
    with pytest.raises(ValueError, match="trusted"):
        configured_pair(model, EPOCH, ["a", "b"], 10.0, times)


@pytest.mark.parametrize(
    "bad",
    [
        {"orbit": {"j3": 1}},
        {"orbit": {"drag": True}},
        {"orbit": {"srp": True}},
        {"orbit": {"drag": True}, "environment": {"density_kg_m3": 1e-11, "atmosphere_model": "exponential"}},
        {"orbit": {}, "environment": {"jd_utc_start": 0.0}},
        {"orbit": {}, "frames": {"eop_path": "/tmp/file"}},
        {"orbit": {"j2": True, "spherical_harmonics": {"enabled": True, "terms": []}}},
        {"orbit": {"spherical_harmonics": {"enabled": True, "coeff_path": "external"}}},
        {"orbit": {}, "deputy": {"impulses": [{"time_s": 0.0, "delta_v_km_s": [0, 0, 0]}]}},
        {"orbit": {}, "deputy": {"burns": [{"start_s": 1.0, "end_s": 2.0, "acceleration_eci_km_s2": [False, 0, 0]}]}},
        {"orbit": {}, "chief": {"module": "not_allowed"}},
        {"orbit": {}, "chief": {"mass_kg": 0}},
    ],
)
def test_unsupported_config_rejected(bad):
    req, *_ = case()
    req["settings"]["onp"]["force_model"] = bad
    with pytest.raises(ValueError):
        fit_structure(req, pin(req))


@pytest.mark.parametrize(
    "environment",
    [
        {
            "atmosphere_model": "exponential",
            "exponential_reference_altitude_km": 500.0,
            "exponential_reference_density_kg_m3": 1e-11,
            "exponential_scale_height_km": 50.0,
        },
        {"atmosphere_model": "ussa1976"},
        {"atmosphere_model": "nrlmsise00", "nrlmsise00_f107": 150.0, "nrlmsise00_f107a": 147.0, "nrlmsise00_ap": 5.0},
    ],
)
def test_atmosphere_paths(environment):
    vehicle = dict(mass_kg=60.0, area_m2=3.0, cd=2.4)
    model = dict(orbit=dict(drag=True), environment=environment, chief=vehicle, deputy=dict(vehicle, area_m2=0.0))
    times = np.array([0.0, 10.0, 20.0])
    a, b = configured_pair(model, EPOCH, ["a", "b"], 10.0, times)
    x = a.trajectory(np.array(CHIEF), times)
    assert np.linalg.norm(x - b.trajectory(np.array(CHIEF), times)) > 1e-12


def test_external_body_history_is_used_and_cannot_end_at_discovery():
    times = np.array([0.0, 10.0, 20.0])
    env = dict(moon_ephemeris_time_s=[0.0, 20.0], moon_ephemeris_eci_km=[[0.0, 380000.0, 0.0], [0.0, 380000.0, 20.0]])
    model = dict(orbit=dict(third_body_moon=True), environment=env)
    a, _ = configured_pair(model, EPOCH, ["a", "b"], 10.0, times)
    prop = OrbitPropagator(integrator="rk4", numeric_backend="python", plugins=[third_body_moon_plugin])
    x = prop.propagate(np.array(CHIEF), 10.0, 0.0, np.zeros(3), dict(env, jd_utc_start=JD), OrbitContext(MU, 1.0))
    np.testing.assert_allclose(x, a.trajectory(np.array(CHIEF), times)[1], atol=1e-11, rtol=0)
    env["moon_ephemeris_time_s"][-1] = 10.0
    with pytest.raises(ValueError, match="coverage"):
        configured_pair(model, EPOCH, ["a", "b"], 10.0, times)


def test_late_impulse_cannot_resolve_an_ambiguous_selection():
    req, sel, hold = case(drift=0.002)
    req["settings"]["onp"].pop("force_model")
    late = dict(orbit=dict(j2=True), deputy=dict(impulses=[dict(time_s=3000.0, delta_v_km_s=[0.001, 0.0, 0.0])]))
    raw = raw_plan(req, "targeted", {"coast": "j2", "late": late})
    plan = search.compile_structure_search(raw, pin(raw))
    packet = search.issue_structure_search(plan, plan["sha256"], req, pin(req))
    result = score(packet, sel, hold)
    assert result["selection"]["outcome"] == "ambiguous"
    assert set(result["selection"]["alternatives"]) == {"coast/free", "late/free"}
    assert result["confirmation"]["outcome"] == "free_state_preferred"
    assert result["confirmation_best"] == "coast/free"
    assert result["outcome"] == "ambiguous"
    assert result["confirmed_ids"] == []

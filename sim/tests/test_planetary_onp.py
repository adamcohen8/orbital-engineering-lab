"""Independent numerical and contract tests for native planetary ONP.

Reference forces use SciPy associated Legendre functions and finite differences,
not the production solid-harmonic recurrence. Physics tolerances are fixed here.
"""

import json
import math
import re
import sqlite3

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import lpmv

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.definitions import BODIES
from sim.dynamics.planetary.preparation import prepare_environment
from sim.dynamics.planetary.propagation import PlanetaryForcePlan, PlanetaryPropagator
from sim.dynamics.planetary.runtime import initial_truth


def scenario(body="mars", duration=120.0, planetary=None, state=None):
    return {
        "scenario_name": "planetary_test",
        "objects": {
            "probe": {
                "kind": "satellite",
                "specs": {
                    "mass_kg": 100.0,
                    "cd": 2.2,
                    "drag_area_m2": 1.0,
                    "cr": 1.3,
                    "srp_area_m2": 2.0,
                },
                "initial_state": state
                or {
                    "position_inertial_km": [
                        10000.0 if body not in {"mars", "moon"} else 4000.0,
                        100.0,
                        200.0,
                    ],
                    "velocity_inertial_km_s": [-0.1, 3.0, 0.2],
                },
            }
        },
        "simulator": {
            "central_body": body,
            "initial_jd_utc": 2457065.5,
            "duration_s": duration,
            "dt_s": 5.0,
            "planetary": planetary or {},
            "dynamics": {"orbit": {"integrator": "rkf78"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }


def prepared(raw):
    cfg = scenario_config_from_dict(raw)
    env = prepare_environment(cfg)
    plan = PlanetaryForcePlan(
        env,
        **{
            k: cfg.objects["probe"].specs[k]
            for k in ("mass_kg", "cd", "drag_area_m2", "cr", "srp_area_m2")
        },
    )
    return cfg, env, plan


def test_planetary_qualification_checks_reference_even_in_optimized_python(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    from types import ModuleType

    root = Path(__file__).resolve().parents[2]
    script = root / "rust/oel-orbit/benchmarks/qualify_planetary.py"
    monkeypatch.chdir(root)
    # A kernel mismatch must stop before SPICE or any simulation is needed.
    monkeypatch.setitem(sys.modules, "spiceypy", ModuleType("spiceypy"))
    namespace = {"__name__": "qualification_test"}
    exec(compile(script.read_bytes(), str(script), "exec", optimize=1), namespace)
    namespace["load_simulation_yaml"] = lambda *_: pytest.fail("Accepted wrong kernel")
    wrong = tmp_path / "wrong.tpc"
    wrong.write_text("wrong kernel")
    output = tmp_path / "qualification.json"
    with pytest.raises(ValueError, match="kernel hash mismatch"):
        namespace["qualify"](wrong, wrong, output)
    assert not output.exists()


def test_body_constants_match_original_naif_sources():
    from sim.dynamics.planetary.definitions import BODIES
    from sim.dynamics.planetary.resources import DATA_ROOT

    gm = (DATA_ROOT / "gm_de440.tpc").read_text()
    pck = (DATA_ROOT / "pck00008.tpc").read_text()
    for body in BODIES.values():
        value = re.search(rf"BODY{body.center_id}_GM\s*=\s*\(\s*([^\s)]+)", gm)
        assert float(value[1].replace("D", "E")) == body.mu_km3_s2
        if body.body_id != "sun":
            radii = re.search(rf"BODY{body.center_id}_RADII\s*=\s*\(\s*([^\s)]+)", pck)
            assert float(radii[1]) == body.reference_radius_km


def potential(gravity, r):
    distance = np.linalg.norm(r)
    latitude = r[2] / distance
    longitude = math.atan2(r[1], r[0])
    c = gravity.compiled
    value = 0.0
    for n in range(2, c.n_max + 1):
        for m in range(min(n, c.m_max) + 1):
            normalization = math.sqrt(
                (1.0 if m == 0 else 2.0)
                * (2 * n + 1)
                * math.factorial(n - m)
                / math.factorial(n + m)
            )
            p = (-1.0) ** m * lpmv(m, n, latitude) * normalization
            value += (
                (gravity.radius_km / distance) ** n
                * p
                * (
                    c.c_nm[n, m] * math.cos(m * longitude)
                    + c.s_nm[n, m] * math.sin(m * longitude)
                )
            )
    return gravity.mu_km3_s2 / distance * value


def reference_harmonic(gravity, r):
    # Five-point Cartesian potential gradient, in km/s2.
    h = 0.05
    result = []
    for axis in range(3):
        delta = np.eye(3)[axis] * h
        result.append(
            (
                -potential(gravity, r + 2 * delta)
                + 8 * potential(gravity, r + delta)
                - 8 * potential(gravity, r - delta)
                + potential(gravity, r - 2 * delta)
            )
            / (12 * h)
        )
    return np.array(result)


@pytest.mark.parametrize("degree", [2, 8, 20, 40, 80])
@pytest.mark.parametrize(
    "r",
    [
        [4000.0, 100.0, 200.0],
        [-4000.0, 1e-8, 500.0],
        [1.0, 2.0, 4000.0],
        [0.0, 0.0, 4000.0],
        [1.0e8, 1.0e4, 2.0e4],
    ],
)
def test_gmm2b_independent_force(degree, r):
    _, env, plan = prepared(
        scenario(planetary={"gravity": {"model": "gmm2b_static", "max_degree": degree}})
    )
    rotation, _ = env.gravity_frame.evaluate(37.0)
    r = np.array(r)
    x = np.r_[rotation.T @ r, [0.0, 0.0, 0.0]]
    got = plan.stage(37.0, x)[1]["forces_km_s2"]["harmonics"]
    expected = rotation.T @ reference_harmonic(env.gravity, r)
    np.testing.assert_allclose(got, expected, atol=3e-11, rtol=0.0)


def test_mars_accepts_full_gmm2b80_and_moon_pds1200_without_widening_other_models():
    """Bundled Mars and custom Moon fields have explicit native envelopes."""

    _, default_env, _ = prepared(
        scenario("mars", planetary={"gravity": {"model": "gmm2b_static"}})
    )
    assert default_env.gravity.compiled.n_max == 20
    assert default_env.gravity.compiled.m_max == 20
    _, env, _ = prepared(
        scenario(
            "mars",
            planetary={
                "gravity": {
                    "model": "gmm2b_static",
                    "max_degree": 80,
                    "max_order": 80,
                }
            },
        )
    )
    assert env.gravity.compiled.n_max == 80
    assert env.gravity.compiled.m_max == 80
    with pytest.raises(ValueError, match="degree 2..1200"):
        scenario_config_from_dict(
            scenario(
                "moon",
                planetary={
                    "gravity": {
                        "model": "pds_sha_static",
                        "max_degree": 1201,
                        "max_order": 1201,
                        "coeff_path": "moon.sha",
                        "label_path": "moon.lbl",
                        "frame_id": "MOON_FIXED",
                    }
                },
            )
        )


@pytest.mark.parametrize("body", ["mercury", "venus"])
def test_lunar_limit_does_not_expand_other_pds_models(body):
    with pytest.raises(ValueError, match="degree 2..20"):
        scenario_config_from_dict(scenario(body, planetary={"gravity": {
            "model": "pds_sha_static", "max_degree": 21, "max_order": 21,
            "coeff_path": "gravity.sha", "label_path": "gravity.lbl", "frame_id": "FIXED",
        }}))


def test_pds_repeated_loads_isolate_arrays_and_validate_current_bytes(tmp_path):
    import csv

    from sim.dynamics.planetary.gravity import load_pds_sha

    coeff = tmp_path / "moon.sha"
    label = tmp_path / "moon.lbl"
    label.write_text('TARGET_NAME = "MOON"\n')
    rows = "1737.4,4902.8,0,2,2,1,0,0\n2,0,0.25,0,0,0\n2,1,0,-0.0,0,0\n2,2,0,0,0,0\n"
    coeff.write_text(rows)

    def load(order=2, **kwargs):
        return load_pds_sha(
            coeff, label, body_id="moon", frame_id="FIXED", degree=2, order=order, **kwargs
        )

    first = load()
    first.compiled.c_nm.setflags(write=True)
    first.compiled.c_nm[2, 0] = 9.0
    second = load()
    assert second.metadata() == first.metadata()
    assert second.compiled.terms[0] is not first.compiled.terms[0]
    assert not second.compiled.c_nm.flags.writeable
    assert second.compiled.c_nm[2, 0] == 0.25
    assert np.signbit(second.compiled.s_nm[2, 1])
    previous_limit = csv.field_size_limit(3)
    try:
        with pytest.raises(csv.Error, match="field larger"):
            load()
    finally:
        csv.field_size_limit(previous_limit)
    assert load(order=0).compiled.m_max == 0
    with pytest.raises(ValueError, match="harmonic degree limit"):
        load(harmonic_limit=1)

    coeff.write_text(rows.replace("0.25", "0.75"))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load(expected_sha256=first.receipts[0].sha256)
    assert load().compiled.c_nm[2, 0] == 0.75
    label.write_text('TARGET_NAME = "MARS"\n')
    with pytest.raises(ValueError, match="target/body mismatch"):
        load()
    label.write_text('TARGET_NAME = "MOON"\n')
    coeff.write_text(rows + "2,2,0,0,0,0\n")
    with pytest.raises(ValueError, match="duplicate PDS SHA"):
        load(order=0)


def test_large_field_receipt_preserves_digest_and_file_limit(tmp_path):
    from sim.dynamics.planetary.resources import MAX_PDS_SHA_BYTES, MAX_RESOURCE_BYTES, ResourceReceipt

    coeff = tmp_path / "coefficients"
    with coeff.open("wb") as stream:
        stream.truncate(MAX_RESOURCE_BYTES + 1)
    with pytest.raises(ValueError, match="exceeds"):
        ResourceReceipt.read(coeff)
    receipt = ResourceReceipt.read(coeff, max_bytes=MAX_PDS_SHA_BYTES)[0]
    receipt.verify()
    with coeff.open("r+b") as stream:
        stream.write(b"1")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        receipt.verify()
    with coeff.open("ab") as stream:
        stream.write(b"1")
    with pytest.raises(ValueError, match="exceeds"):
        receipt.verify()


@pytest.mark.parametrize("n", [120, 420, 1200])
def test_generic_lunar_pds_sha_degree_reaches_native_plan(tmp_path, n):
    """A complete custom Moon field can select both native evaluation paths."""

    coeff = tmp_path / f"moon{n}.sha"
    rows = [f"1737.4,4902.8,0,{n},{n},1,0,0"]
    for degree in range(n + 1):
        for order in range(degree + 1):
            value = (
                1.0
                if (degree, order) == (0, 0)
                else 1.0e-10
                if (degree, order) == (n, n)
                else 0.0
            )
            rows.append(f"{degree},{order},{value},0,0,0")
    coeff.write_text("\n".join(rows) + "\n")
    label = tmp_path / f"moon{n}.lbl"
    label.write_text('TARGET_NAME = "MOON"\n')
    frame = tmp_path / f"moon{n}-frame.json"
    frame.write_text(
        json.dumps(
            {
                "body_id": "moon",
                "frame_id": f"MOON{n}_FIXED",
                "inertial_axes": "J2000",
                "source": f"Synthetic degree-{n} contract fixture",
                "kind": "euler_series",
                "axes": [2],
                "angles": [{"offset_deg": 0.0, "rate_deg_day": 0.0}],
                "valid_tdb_seconds": [-1.0e12, 1.0e12],
            }
        )
    )
    _, env, plan = prepared(
        scenario(
            "moon",
            planetary={
                "gravity": {
                    "model": "pds_sha_static",
                    "coeff_path": str(coeff),
                    "label_path": str(label),
                    "frame_id": f"MOON{n}_FIXED",
                    "max_degree": n,
                    "max_order": n,
                },
                "gravity_frame": {"model": "resource", "data_path": str(frame)},
            },
        )
    )
    assert env.gravity.compiled.n_max == n
    assert env.gravity.compiled.m_max == n
    # At longitude and latitude zero a single Cnn term has only a radial
    # derivative. Compute the fully normalized sectorial value directly.
    radius = 1800.0
    force = plan.stage(30.0, np.array([radius, 0., 0., 0., 1.6, 0.]))[1][
        "forces_km_s2"
    ]["harmonics"]
    # Evaluate the central-binomial expression in log space so the fixture
    # also covers degree 1200 without converting a huge integer to float.
    pnn = math.exp(
        0.5 * (math.log(2 * (2 * n + 1)) + math.lgamma(2 * n + 1) - 2 * math.lgamma(n + 1))
        - n * math.log(2)
    )
    radial = -4902.8 / radius**2 * (n + 1) * (1737.4 / radius)**n * pnn * 1.e-10
    np.testing.assert_allclose(force, [radial, 0., 0.], rtol=1.e-10, atol=1.e-24)


@pytest.mark.parametrize("body", ["mars", "moon", "venus", "sun"])
@pytest.mark.parametrize("method", ["rk4", "rkf78", "dopri5"])
def test_circular_kepler(body, method):
    cfg, env, plan = prepared(scenario(body, duration=600.0))
    radius = 1.5e8 if body == "sun" else 10000.0
    speed = math.sqrt(env.gravity.mu_km3_s2 / radius)
    x = np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
    propagator = PlanetaryPropagator(
        plan, {"integrator": method, "adaptive_atol": 1e-12, "adaptive_rtol": 1e-12}
    )
    for t in np.arange(0.0, 600.0, 5.0):
        x = propagator.propagate(x, 5.0, t)
    angle = speed / radius * 600.0
    expected = np.array(
        [
            radius * math.cos(angle),
            radius * math.sin(angle),
            0.0,
            -speed * math.sin(angle),
            speed * math.cos(angle),
            0.0,
        ]
    )
    np.testing.assert_allclose(x[:3], expected[:3], atol=2e-6, rtol=0.0)
    np.testing.assert_allclose(x[3:], expected[3:], atol=2e-9, rtol=0.0)


@pytest.mark.parametrize("body,gravity", [(body, "point_mass") for body in BODIES] + [("mars", "gmm2b_static")])
def test_schwarzschild_uses_selected_gravity_and_primary_relative_state(body, gravity):
    raw = scenario(body, planetary={"gravity": {"model": gravity}})
    orbit = raw["simulator"]["dynamics"]["orbit"]
    orbit["schwarzschild"] = {"enabled": True}
    _, env, plan = prepared(raw)
    mu = env.gravity.mu_km3_s2
    radius = 3 * env.body.reference_radius_km
    pos = np.array([0.6, 0.8, 0.0]) * radius
    vel = np.array([0.3, -0.6, 0.8]) * math.sqrt(mu / radius)
    state = np.r_[pos, vel]
    expected = mu / (299792.458**2 * radius**3) * (
        (4 * mu / radius - vel @ vel) * pos + 4 * (pos @ vel) * vel
    )
    total, diag = plan.stage(37.0, state)
    np.testing.assert_allclose(diag["forces_km_s2"]["schwarzschild"], expected, rtol=3e-15, atol=0)
    assert env.metadata()["forces"]["schwarzschild"]["enabled"]
    orbit["schwarzschild"]["enabled"] = False
    _, off_env, off = prepared(raw)
    off_total, off_diag = off.stage(37.0, state)
    assert "schwarzschild" not in off_diag["forces_km_s2"]
    np.testing.assert_array_equal(total, off_total + diag["forces_km_s2"]["schwarzschild"])
    del orbit["schwarzschild"]
    _, legacy_env, legacy = prepared(raw)
    assert legacy_env.digest == off_env.digest != env.digest
    np.testing.assert_array_equal(off_total, legacy.stage(37.0, state)[0])


def test_solar_schwarzschild_advances_periapsis_during_propagation():
    mu = BODIES["sun"].mu_km3_s2
    a, e = 5.8e7, 0.2
    period = 2 * math.pi * math.sqrt(a**3 / mu)
    raw = scenario("sun", duration=math.ceil(period))
    raw["simulator"]["dt_s"] = 1.0
    settings = raw["simulator"]["dynamics"]["orbit"]
    settings.update(adaptive_atol=1e-13, adaptive_rtol=1e-13)
    angles = []
    for enabled in (False, True):
        settings["schwarzschild"] = {"enabled": enabled}
        _, _, plan = prepared(raw)
        prop = PlanetaryPropagator(plan, settings)
        state = np.array([a * (1-e), 0, 0, 0, math.sqrt(mu * (1+e) / (a * (1-e))), 0])
        for i in range(128):
            state = prop.propagate(state, period / 128, i * period / 128)
        r, v = state[:3], state[3:]
        ecc = np.cross(v, np.cross(r, v)) / mu - r / np.linalg.norm(r)
        angles.append(math.atan2(ecc[1], ecc[0]))
    predicted = 6 * math.pi * mu / (a * (1 - e**2) * 299792.458**2)
    assert abs(angles[0]) < 1e-4 * predicted
    assert angles[1] - angles[0] == pytest.approx(predicted, rel=2e-4)


def test_atmosphere_original_samples_and_boundaries():
    _, env, _ = prepared(
        scenario(
            planetary={"atmosphere": {"model": "mars_reference_table"}},
            state={
                "position_inertial_km": [3546.19, 0.0, 0.0],
                "velocity_inertial_km_s": [0.0, 3.0, 0.0],
            },
        )
    )
    a = env.atmosphere
    for h, rho in zip(a.heights, a.densities):
        sample = a.sample([3396.19 + h, 0.0, 0.0])
        assert sample.density_kg_m3 == pytest.approx(rho, rel=3e-13)
    mid = (a.heights[30] + a.heights[31]) / 2
    sample = a.sample([3396.19 + mid, 0.0, 0.0])
    assert sample.density_kg_m3 == pytest.approx(
        math.sqrt(a.densities[30] * a.densities[31]), rel=3e-13
    )
    with pytest.raises(ValueError, match="outside"):
        a.sample([3396.19 + 170.0, 0.0, 0.0])
    from dataclasses import replace

    vacuum = replace(a, policy="vacuum_above").sample([3396.19 + 170.0, 0.0, 0.0])
    assert vacuum.density_kg_m3 == 0.0 and not vacuum.within_domain
    with pytest.raises(ValueError, match="outside"):
        replace(a, policy="vacuum_above").sample([3396.19 + 130.0, 0.0, 0.0])


def test_drag_units_rotation_and_wind():
    selections = {
        "atmosphere": {
            "model": "exponential",
            "altitude_datum": {"kind": "radial_sphere", "radius_km": 3396.19},
            "altitude_domain_km": [0.0, 2000.0],
            "reference_density_kg_m3": 1e-8,
            "reference_altitude_km": 600.0,
            "scale_height_km": 20.0,
            "wind_body_m_s": [30.0, -20.0, 10.0],
        },
        "drag": {"enabled": True},
    }
    _, env, plan = prepared(scenario(planetary=selections))
    rotation, derivative = env.atmosphere_frame.evaluate(0.0)
    rb = np.array([3996.19, 0.0, 0.0])
    vb = np.array([0.0, 3.0, 0.0])
    r = rotation.T @ rb
    v = rotation.T @ (vb - derivative @ r)
    total, diag = plan.stage(0.0, np.r_[r, v])
    relative = rotation.T @ (vb - np.array([30.0, -20.0, 10.0]) / 1000.0)
    expected = -0.5 * 1e-8 * 2.2 / 100.0 * np.linalg.norm(relative) * 1000.0 * relative
    got = np.array(diag["forces_km_s2"]["drag"])
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-18)
    assert np.dot(got, relative) < 0.0
    zero_v = rotation.T @ (np.array([30.0, -20.0, 10.0]) / 1000.0 - derivative @ r)
    assert (
        np.linalg.norm(plan.stage(0.0, np.r_[r, zero_v])[1]["forces_km_s2"]["drag"])
        < 1e-28
    )


def test_rotation_derivative_and_state_roundtrip():
    for body in ("mars", "moon", "neptune", "venus", "sun"):
        _, env, _ = prepared(scenario(body))
        frame = env.atmosphere_frame
        r, d = frame.evaluate(50.0)
        plus = frame.evaluate(50.5)[0]
        minus = frame.evaluate(49.5)[0]
        np.testing.assert_allclose(d, plus - minus, atol=2e-11, rtol=0.0)
        x = np.array([4000.0, 100.0, 500.0])
        v = np.array([-0.2, 3.0, 1.0])
        np.testing.assert_allclose(
            r.T @ (r @ v + d @ x) - r.T @ d @ x, v, atol=2e-15, rtol=0.0
        )


def test_sun_srp_no_self_shadow():
    _, env, plan = prepared(scenario("sun", planetary={"srp": {"enabled": True}}))
    distance = 149597870.7
    force = plan.stage(0.0, [distance, 0.0, 0.0, 0.0, 30.0, 0.0])[1]["forces_km_s2"][
        "srp"
    ]
    assert force[0] == pytest.approx(
        1361.0 / 299792458.0 * 1.3 * 2.0 / 100.0 / 1000.0, rel=2e-15
    )
    assert force[1:] == [0.0, 0.0]
    with pytest.raises(ValueError, match="eclipse"):
        prepared(
            scenario(
                "sun",
                planetary={"srp": {"enabled": True, "shadow_model": "cylindrical"}},
            )
        )


def test_combined_reference_trajectory_and_repeatability():
    # Deliberately frozen, controlled broad-domain atmosphere isolates integration.
    selections = {
        "gravity": {"model": "gmm2b_static", "max_degree": 8},
        "atmosphere": {
            "model": "exponential",
            "altitude_datum": {"kind": "radial_sphere", "radius_km": 3396.19},
            "altitude_domain_km": [0.0, 2000.0],
            "reference_density_kg_m3": 1e-8,
            "reference_altitude_km": 600.0,
            "scale_height_km": 100.0,
        },
        "drag": {"enabled": True},
    }
    cfg, env, plan = prepared(scenario(duration=120.0, planetary=selections))
    truth = initial_truth(cfg.objects["probe"], env)
    x0 = np.r_[truth.position_eci_km, truth.velocity_eci_km_s]

    def derivative(t, x):
        r = x[:3]
        v = x[3:]
        radius = np.linalg.norm(r)
        R, _ = env.gravity_frame.evaluate(t)
        A, D = env.atmosphere_frame.evaluate(t)
        rel = A.T @ (A @ v + D @ r)
        rho = 1e-8 * math.exp(-(radius - 3396.19 - 600.0) / 100.0)
        a = (
            -env.gravity.mu_km3_s2 * r / radius**3
            + R.T @ reference_harmonic(env.gravity, R @ r)
            - 0.5 * rho * 2.2 / 100.0 * np.linalg.norm(rel) * 1000.0 * rel
        )
        return np.r_[v, a]

    ref = solve_ivp(
        derivative, (0.0, 120.0), x0, method="DOP853", rtol=2e-12, atol=2e-13
    ).y[:, -1]
    results = []
    for method, dt in (("rkf78", 120.0), ("rk4", 2.0), ("rk4", 1.0)):
        p = PlanetaryPropagator(
            plan, {"integrator": method, "adaptive_rtol": 1e-12, "adaptive_atol": 1e-12}
        )
        x = x0.copy()
        for t in np.arange(0.0, 120.0, dt):
            x = p.propagate(x, dt, t)
        np.testing.assert_allclose(x[:3], ref[:3], atol=3e-6, rtol=0.0)
        np.testing.assert_allclose(x[3:], ref[3:], atol=3e-9, rtol=0.0)
        results.append(x)
    assert np.linalg.norm(results[2] - ref) < np.linalg.norm(results[1] - ref)
    np.testing.assert_array_equal(
        plan.native.propagate(x0.tolist(), 0.0, 120.0, "rkf78", 1e-12, 1e-12)[0],
        results[0],
    )


@pytest.mark.parametrize(
    "override",
    [{"orbit_substep_s": "2.5"}, {"adaptive_atol": None, "adaptive_rtol": None}],
    ids=["numeric-substep-string", "null-adaptive-tolerances"],
)
def test_planetary_session_steps_with_valid_optional_integrator_settings(tmp_path, override):
    from sim.api import SimulationSession
    from sim.config.scenario.planetary import validate_planetary_scenario

    def advance(settings, output_dir):
        raw = scenario(duration=5.0)
        raw["simulator"]["dynamics"]["orbit"].update(settings)
        raw["outputs"]["output_dir"] = str(output_dir)
        cfg = scenario_config_from_dict(raw)
        validate_planetary_scenario(cfg)
        session = SimulationSession(cfg)
        session.reset()
        snapshot = session.step()
        assert snapshot.time_s == 5.0
        return snapshot.truth["probe"]

    settings = {"orbit_substep_s": 2.5}
    reference = advance(settings, tmp_path / "reference")
    actual = advance({**settings, **override}, tmp_path / "actual")
    np.testing.assert_array_equal(actual, reference)


def test_config_roundtrip_and_consumer_boundaries(tmp_path):
    from sim.api import SimulationSession

    # Keep this producer-owned index isolated from the repository-level
    # ``outputs`` directory used by unrelated full-suite tests.  The contract
    # under test is the Mars/J2000 metadata itself, not a shared output path.
    raw = scenario(duration=10.0)
    raw["outputs"]["output_dir"] = str(tmp_path / "planetary")
    cfg, env, _ = prepared(raw)
    assert scenario_config_from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    session = SimulationSession(cfg)
    first = session.reset()
    assert first.state_metadata["origin_center_id"] == 499
    session.step()
    result = session.run()
    assert result.snapshot(0).state_metadata["origin_center_id"] == 499
    assert "x_inertial_km" in result.to_records(object_id="probe")[0]
    from pathlib import Path

    assert "mars-centered J2000" in Path(result.output_dir, "index.md").read_text()
    from sim.review import ReviewWorkspace

    with sqlite3.connect(result.summary["review_sqlite_path"]) as db:
        assert db.execute("select count(*) from object_state").fetchone()[0] == 0
        assert (
            db.execute(
                "select distinct origin_center_id from planetary_state"
            ).fetchone()[0]
            == 499
        )
    from sim.interchange.adapters.review_store import _require_review_contract

    with pytest.raises(ValueError, match="[Pp]lanetary"):
        _require_review_contract(
            ReviewWorkspace.open(result.summary["review_sqlite_path"])
        )


@pytest.mark.parametrize(
    "change,match",
    [
        ({"central_body": "bogus"}, "Unsupported"),
        ({"planetary": {"gravity": {"model": "gmm3_static"}}}, "GMM-3"),
        ({"planetary": {"drag": {"enabled": True}}}, "atmosphere"),
        ({"dynamics": {"orbit": {"numeric_backend": "numpy"}}}, "rust"),
        ({"dynamics": {"orbit": {"j2": True}}}, "unsupported"),
        ({"frames": {"model": "simple_gmst"}}, "Non-Earth"),
    ],
)
def test_unsupported_config_fails(change, match):
    raw = scenario()
    raw["simulator"].update(change)
    with pytest.raises(ValueError, match=match):
        scenario_config_from_dict(raw)


def test_resource_tamper_is_detected(tmp_path):
    from sim.dynamics.planetary.resources import DATA_ROOT

    path = tmp_path / "frame.json"
    path.write_bytes((DATA_ROOT / "mars_iau2000_rotation.json").read_bytes())
    _, env, _ = prepared(
        scenario(
            planetary={
                "atmosphere_frame": {"model": "resource", "data_path": str(path)}
            }
        )
    )
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA256"):
        env.verify_resources()


def test_generic_lunar_gravity_and_ephemeris(tmp_path):
    # Synthetic coefficients explicitly test the data contract, not lunar fidelity.
    from sim.dynamics.planetary.frames import prepare_rotation

    coeff = tmp_path / "moon.sha"
    label = tmp_path / "moon.lbl"
    coeff.write_text(
        "1737.4,4902.8,0,2,2,1,0,0\n2,0,-0.0002,0,0,0\n2,1,0.00001,0.00002,0,0\n2,2,0.00003,-0.00001,0,0\n"
    )
    label.write_text('TARGET_NAME = "MOON"\n')
    frame = prepare_rotation("moon", {"model": "iau2000"}, 2457065.5)
    times = [frame.elapsed_tdb_s(0.0) - 10.0, frame.elapsed_tdb_s(120.0) + 10.0]
    table = tmp_path / "ephem.json"
    table.write_text(
        json.dumps(
            {
                "observer_center_id": 301,
                "inertial_axes": "J2000",
                "aberration": "NONE",
                "position_units": "km",
                "velocity_units": "km/s",
                "time_scale": "TDB",
                "source": "Synthetic static geometric fixture; not an astronomical ephemeris",
                "tdb_seconds_past_j2000": times,
                "states_by_target_center": {
                    "10": [[1.5e8, 2e7, 0.0, 0.0, 0.0, 0.0]] * 2
                },
            }
        )
    )
    raw = scenario(
        "moon",
        planetary={
            "gravity": {
                "model": "pds_sha_static",
                "coeff_path": str(coeff),
                "label_path": str(label),
                "frame_id": "IAU2000_MOON",
                "max_degree": 2,
                "max_order": 2,
            },
            "third_bodies": [{"target_center_id": 10, "mu_km3_s2": 132712440041.27942}],
            "srp": {"enabled": True},
            "ephemeris": {"model": "table", "data_path": str(table)},
        },
    )
    _, env, plan = prepared(raw)
    r = np.array([4000.0, 100.0, 200.0])
    x = np.r_[r, [0.0, 3.0, 0.0]]
    forces = plan.stage(30.0, x)[1]["forces_km_s2"]
    sun = np.array([1.5e8, 2e7, 0.0])
    delta = sun - r
    expected = 132712440041.27942 * (
        delta / np.linalg.norm(delta) ** 3 - sun / np.linalg.norm(sun) ** 3
    )
    np.testing.assert_allclose(
        forces["third_body_10"], expected, atol=2e-20, rtol=1e-12
    )
    R, _ = env.gravity_frame.evaluate(30.0)
    np.testing.assert_allclose(
        forces["harmonics"],
        R.T @ reference_harmonic(env.gravity, R @ r),
        atol=3e-11,
        rtol=0.0,
    )
    raw["simulator"]["duration_s"] = 150.0
    with pytest.raises(ValueError, match=r"ephem.json.*requested interval.*supported interval"):
        prepared(raw)
    raw["simulator"]["duration_s"] = 120.0
    document = json.loads(table.read_text())
    document["states_by_target_center"]["010"] = document["states_by_target_center"][
        "10"
    ]
    table.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="canonical integers"):
        prepared(raw)
    del document["states_by_target_center"]["010"]
    table.write_text(json.dumps(document))
    raw["simulator"]["planetary"]["ephemeris"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        prepared(raw)


@pytest.mark.parametrize("ecc", [0.5, 1.5])
def test_elliptic_and_hyperbolic_independent_integration(ecc):
    raw = scenario(
        duration=600.0,
        state={
            "reference_axes": "J2000",
            "coes": {
                "a_km": 10000.0 if ecc < 1.0 else -10000.0,
                "ecc": ecc,
                "inc_deg": 20.0,
                "raan_deg": 30.0,
                "argp_deg": 40.0,
                "true_anomaly_deg": 0.0,
            },
        },
    )
    if ecc > 1.0:
        raw["objects"]["probe"]["initial_state"] = {
            "position_inertial_km": [5000.0, 0.0, 0.0],
            "velocity_inertial_km_s": [
                0.0,
                math.sqrt(42828.37362069909 * (2.0 / 5000.0 + 1.0 / 10000.0)),
                0.0,
            ],
        }
    cfg, env, plan = prepared(raw)
    truth = initial_truth(cfg.objects["probe"], env)
    x = np.r_[truth.position_eci_km, truth.velocity_eci_km_s]

    def f(t, x):
        return np.r_[x[3:], -env.gravity.mu_km3_s2 * x[:3] / np.linalg.norm(x[:3]) ** 3]

    ref = solve_ivp(f, (0.0, 600.0), x, method="DOP853", rtol=2e-13, atol=2e-14).y[
        :, -1
    ]
    got = np.array(
        plan.native.propagate(x.tolist(), 0.0, 600.0, "rkf78", 1e-12, 1e-12)[0]
    )
    np.testing.assert_allclose(got[:3], ref[:3], atol=2e-6, rtol=0.0)
    np.testing.assert_allclose(got[3:], ref[3:], atol=2e-9, rtol=0.0)


def test_planetary_impact_and_body_identity(tmp_path):
    from sim.api import SimulationSession

    raw = scenario(
        duration=30.0,
        state={
            "position_inertial_km": [3400.0, 0.0, 0.0],
            "velocity_inertial_km_s": [-1.0, 0.0, 0.0],
        },
    )
    raw["outputs"]["output_dir"] = str(tmp_path / "impact")
    result = SimulationSession(raw).run()
    assert result.summary["termination_reason"] == "central_body_impact"
    assert result.summary["central_body"] == "mars"
    assert result.summary["termination_time_s"] == 5.0


def test_earth_default_explicit_parity():
    from pathlib import Path

    from sim.config.scenario_yaml import load_simulation_yaml

    cfg = load_simulation_yaml(
        Path(__file__).resolve().parents[2] / "configs/automation_smoke.yaml"
    )
    raw = cfg.to_dict()
    raw["simulator"]["central_body"] = "earth"
    assert scenario_config_from_dict(raw).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("field", ["dry_mass_kg", "fuel_mass_kg"])
@pytest.mark.parametrize("value", [0.0, 200.0])
def test_planetary_rejects_unsupported_mass_fields(field, value):
    raw = scenario()
    raw["objects"]["probe"]["specs"][field] = value
    with pytest.raises(ValueError, match="fixed total mass_kg"):
        scenario_config_from_dict(raw)


def test_planetary_preserves_fixed_initial_attitude(tmp_path):
    from sim.api import SimulationSession

    raw = scenario(duration=10.0)
    initial = raw["objects"]["probe"]["initial_state"]
    initial.update(attitude_quat_bn=[0.0, 1.0, 0.0, 0.0], angular_rate_body_rad_s=[1.0, 2.0, 3.0])
    raw["outputs"]["output_dir"] = str(tmp_path / "fixed_attitude")
    result = SimulationSession(raw).run()
    history = result.state_history("probe")
    np.testing.assert_array_equal(history[:, 6:10], np.tile(initial["attitude_quat_bn"], (len(history), 1)))
    np.testing.assert_array_equal(history[:, 10:13], np.tile(initial["angular_rate_body_rad_s"], (len(history), 1)))


def test_planetary_anomaly_alias_precedence_matches_earth():
    from sim.runtime.state_initialization import _rv_from_initial_state

    raw = scenario(state={"coes": {"a_km": 4000.0, "ta_deg": 90.0, "true_anomaly_deg": 0.0}, "reference_axes": "J2000"})
    cfg, env, _ = prepared(raw)
    expected_position, _ = _rv_from_initial_state({"coes": raw["objects"]["probe"]["initial_state"]["coes"]})
    np.testing.assert_array_equal(initial_truth(cfg.objects["probe"], env).position_eci_km, expected_position)


@pytest.mark.parametrize("model,extra", [
    ("none", {"data_path": "unused.json"}),
    ("none", {"sha256": "0" * 64}),
    ("mars_reference_table", {"data_path": "unused.json"}),
    ("mars_reference_table", {"reference_density_kg_m3": 1.0}),
    ("table", {"data_path": "unused.json", "wind_body_m_s": [1.0, 0.0, 0.0]}),
    ("exponential", {"sha256": "0" * 64}),
])
def test_atmosphere_rejects_options_for_other_models(model, extra):
    with pytest.raises(ValueError, match="does not accept"):
        scenario_config_from_dict(scenario(planetary={"atmosphere": {"model": model, **extra}}))


def test_builtin_atmosphere_verifies_optional_pin():
    from sim.dynamics.planetary.resources import DATA_ROOT, ResourceReceipt

    selection = {"model": "mars_reference_table", "sha256": "0" * 64}
    state = {"position_inertial_km": [3546.19, 0.0, 0.0], "velocity_inertial_km_s": [0.0, 3.0, 0.0]}
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prepared(scenario(planetary={"atmosphere": selection}, state=state))
    selection["sha256"] = ResourceReceipt.read(DATA_ROOT / "mars_reference_atmosphere.json")[0].sha256
    _, env, _ = prepared(scenario(planetary={"atmosphere": selection}, state=state))
    assert env.atmosphere.receipt.sha256 == selection["sha256"]


@pytest.mark.parametrize("method", ["rk4", "rkf78", "dopri5", "adaptive"])
@pytest.mark.parametrize("failing_first", [True, False])
def test_harmonic_domain_exit_keeps_last_valid_sample_and_rolls_back_all_objects(tmp_path, method, failing_first):
    from copy import deepcopy

    from sim.api import SimulationSession

    raw = scenario(duration=30.0, planetary={"gravity": {"model": "gmm2b_static"}}, state={
        "position_inertial_km": [3405.0, 0.0, 0.0], "velocity_inertial_km_s": [-1.0, 0.0, 0.0],
    })
    raw["simulator"]["dynamics"]["orbit"]["integrator"] = method
    safe = deepcopy(raw["objects"]["probe"])
    safe["initial_state"] = {"position_inertial_km": [4000.0, 0.0, 0.0], "velocity_inertial_km_s": [0.0, 3.0, 0.0]}
    raw["objects"] = {"probe": raw["objects"]["probe"], "safe": safe} if failing_first else {"safe": safe, "probe": raw["objects"]["probe"]}
    raw["outputs"]["output_dir"] = str(tmp_path / "domain_exit")
    session = SimulationSession(raw)
    result = session.run()
    assert result.summary["termination_reason"] == "primary_gravity_domain_exit"
    assert result.summary["termination_object_id"] == "probe"
    assert result.summary["termination_time_s"] == 5.0
    np.testing.assert_array_equal(result.time_s, [0.0, 5.0])
    event = result.summary["gravity_domain_exit"]
    assert event["attempted_end_time_s"] == 10.0
    assert not event["physical_impact_recorded"]
    for oid in ("probe", "safe"):
        history = result.state_history(oid)
        assert np.all(np.linalg.norm(history[:, :3], axis=1) > 3397.0)
        truth = session._engine.agents[oid].truth
        np.testing.assert_array_equal(np.r_[truth.position_eci_km, truth.velocity_eci_km_s,
                                            truth.attitude_quat_bn, truth.angular_rate_body_rad_s,
                                            truth.mass_kg], history[-1])
    with sqlite3.connect(tmp_path / "domain_exit/review/run.sqlite") as conn:
        assert conn.execute("SELECT max(time_s) FROM planetary_state").fetchone()[0] == 5.0
        assert conn.execute("SELECT count(*) FROM planetary_state").fetchone()[0] == 4


def test_atmosphere_errors_are_not_reclassified_as_gravity_domain_exit(tmp_path):
    from sim.api import SimulationSession

    raw = scenario(planetary={"gravity": {"model": "gmm2b_static"}, "atmosphere": {"model": "mars_reference_table"}}, state={
        "position_inertial_km": [3546.19, 0.0, 0.0], "velocity_inertial_km_s": [50.0, 0.0, 0.0],
    })
    raw["outputs"]["output_dir"] = str(tmp_path / "atmosphere_error")
    with pytest.raises(ValueError, match="atmosphere altitude"):
        SimulationSession(raw).run()


def test_mars_solar_geometry_and_cylindrical_shadow(tmp_path):
    from sim.dynamics.planetary.frames import prepare_rotation

    frame = prepare_rotation("mars", {"model": "iau2000"}, 2457065.5)
    table = tmp_path / "mars_sun.json"
    table.write_text(
        json.dumps(
            {
                "observer_center_id": 499,
                "inertial_axes": "J2000",
                "aberration": "NONE",
                "position_units": "km",
                "velocity_units": "km/s",
                "time_scale": "TDB",
                "source": "Synthetic fixed solar geometry for force/shadow checks only",
                "tdb_seconds_past_j2000": [
                    frame.elapsed_tdb_s(0.0) - 1,
                    frame.elapsed_tdb_s(120.0) + 1,
                ],
                "states_by_target_center": {"10": [[2e8, 0, 0, 0, 0, 0]] * 2},
            }
        )
    )
    _, _, plan = prepared(
        scenario(
            planetary={
                "third_bodies": [
                    {"target_center_id": 10, "mu_km3_s2": 132712440041.27942}
                ],
                "srp": {"enabled": True, "shadow_model": "cylindrical"},
                "ephemeris": {"data_path": str(table)},
            }
        )
    )
    for r in (np.array([4000.0, 0, 0]), np.array([-4000.0, 0, 0])):
        forces = plan.stage(37.0, np.r_[r, [0, 3, 0]])[1]["forces_km_s2"]
        delta = np.array([2e8, 0, 0]) - r
        expected = 132712440041.27942 * (
            delta / np.linalg.norm(delta) ** 3 - np.array([1 / (2e8) ** 2, 0, 0])
        )
        np.testing.assert_allclose(
            forces["third_body_10"], expected, atol=2e-20, rtol=1e-12
        )
        if r[0] < 0:
            assert forces["srp"] == [0, 0, 0]
        else:
            pressure = 1361 / 299792458 * (149597870.7 / np.linalg.norm(delta)) ** 2
            np.testing.assert_allclose(
                forces["srp"],
                [-pressure * 1.3 * 2 / 100 / 1000, 0, 0],
                rtol=2e-15,
                atol=0,
            )


def test_sun_external_planet_uses_differential_geometry(tmp_path):
    from sim.dynamics.planetary.frames import prepare_rotation

    frame = prepare_rotation("sun", {"model": "iau2000"}, 2457065.5)
    p = tmp_path / "venus.json"
    p.write_text(
        json.dumps(
            {
                "observer_center_id": 10,
                "inertial_axes": "J2000",
                "aberration": "NONE",
                "position_units": "km",
                "velocity_units": "km/s",
                "time_scale": "TDB",
                "source": "Synthetic Venus center fixture, no astronomy accuracy claim",
                "tdb_seconds_past_j2000": [
                    frame.elapsed_tdb_s(0.0) - 1.0,
                    frame.elapsed_tdb_s(120.0) + 1.0,
                ],
                "states_by_target_center": {
                    "299": [[1e8, 5e7, 0.0, 0.0, 0.0, 0.0]] * 2
                },
            }
        )
    )
    _, env, plan = prepared(
        scenario(
            "sun",
            planetary={
                "third_bodies": [{"target_center_id": 299, "mu_km3_s2": 324858.592}],
                "ephemeris": {"data_path": str(p)},
                "srp": {"enabled": True},
            },
        )
    )
    r = np.array([1.5e8, 0.0, 0.0])
    target = np.array([1e8, 5e7, 0.0])
    delta = target - r
    forces = plan.stage(0.0, np.r_[r, [0.0, 30.0, 0.0]])[1]["forces_km_s2"]
    expected = 324858.592 * (
        delta / np.linalg.norm(delta) ** 3 - target / np.linalg.norm(target) ** 3
    )
    np.testing.assert_allclose(
        forces["third_body_299"], expected, atol=1e-23, rtol=1e-13
    )
    assert forces["srp"][0] > 0.0


def test_planetary_catalog_matches_selected_force_and_gm():
    from sim.dynamics.planetary.preparation import planetary_model_catalog

    catalog = planetary_model_catalog()
    profiles = {(p["central_body"], p["gravity_model"]): p for p in catalog["profiles"]}
    assert set(primary for primary, _ in profiles) == set(BODIES)
    settings = catalog["schwarzschild"]
    assert settings["native_supported"] and settings["default"] is False
    raw = scenario("mars", planetary={"gravity": {"model": "gmm2b_static"}})
    section = raw
    *fields, switch = settings["setting_path"].split(".")
    for field in fields:
        section = section.setdefault(field, {})
    section[switch] = True
    _, env, _ = prepared(raw)
    assert env.selections["schwarzschild"]["enabled"]
    profile = profiles["mars", "gmm2b_static"]
    assert profile["mu_km3_s2"] == env.gravity.mu_km3_s2
    assert profile["mu_km3_s2"] != profiles["mars", "point_mass"]["mu_km3_s2"]
    assert set(profile["rotation_datasets"]) == {"mars_iau1991_rotation.json", "mars_iau2000_rotation.json"}


def test_century_solar_error_names_dataset_and_both_tdb_intervals():
    raw = scenario("sun", duration=36525 * 86400.0)
    raw["simulator"].update(initial_jd_utc=2451545.0, dt_s=86400.0)
    with pytest.raises(ValueError) as error:
        scenario_config_from_dict(raw)
    message = str(error.value)
    assert "sun_iau2000_rotation.json" in message and "IAU2000_SUN" in message
    for date in ("2000-01-01", "2100-01-01"):
        assert date in message
    assert "1972-01-01T00:00:00 to 2031-01-01T12:00:00 TDB" in message


def test_lunar_custom_coverage_includes_endpoints_and_identifies_limiter(tmp_path):
    from sim.dynamics.planetary.frames import prepare_rotation
    from sim.dynamics.planetary.resources import DATA_ROOT

    epoch = 2457065.5
    frame = prepare_rotation("moon", {}, epoch)
    document = json.loads((DATA_ROOT / "moon_iau2000_rotation.json").read_text())
    document["valid_tdb_seconds"] = [frame.elapsed_tdb_s(0), frame.elapsed_tdb_s(120)]
    path = tmp_path / "lunar_short_window.json"
    path.write_text(json.dumps(document))
    raw = scenario("moon", planetary={"atmosphere_frame": {"model": "resource", "data_path": str(path)}})
    scenario_config_from_dict(raw)
    raw["simulator"]["duration_s"] += 5
    with pytest.raises(ValueError, match=r"lunar_short_window.json.*requested interval.*supported interval"):
        scenario_config_from_dict(raw)


def sphere_plan(pole=(0, 0, 1), *, radius=1., conductivity=.0015, absorptivity=.9, seasonal=False, diurnal=True):
    from sim.dynamics.planetary.runtime import PlanetaryDynamics

    mass = 1500 * (4 * math.pi / 3) * radius**3
    cfg = scenario("sun", duration=366 * 86400, planetary={"yarkovsky": {"probe": {
        "radius_m": radius, "conductivity_w_m_k": conductivity, "specific_heat_j_kg_k": 680,
        "rotation_period_s": 1000, "absorptivity": absorptivity, "emissivity": .9,
        "spin_axis_j2000": list(pole),
    }}})
    if seasonal:
        material = cfg["simulator"]["planetary"]["yarkovsky"]["probe"]
        material.update(seasonal=True, diurnal=diurnal)
        if not diurnal:
            del material["rotation_period_s"]
    cfg["objects"]["probe"]["specs"]["mass_kg"] = mass
    normalized = scenario_config_from_dict(cfg)
    env = prepare_environment(normalized)
    return PlanetaryDynamics(env, normalized.objects["probe"], {"integrator": "rk4"}).orbit_propagator


@pytest.mark.parametrize("size", [.001, .049, 1., 30., 500.])
@pytest.mark.parametrize("distance_au", [.3, 1., 5.])
def test_yarkovsky_finite_sphere_complex_dipole(size, distance_au):
    # Independent special-function solution of the regular spherical radial ODE.
    from scipy.special import spherical_jn

    conductivity = .0015
    skin_depth = math.sqrt(conductivity * 1000 / (1500 * 680 * 2 * math.pi))
    radius = size * skin_depth
    pole = np.array([.6, 0., .8])
    plan = sphere_plan(pole, radius=radius, conductivity=conductivity).plan
    state = [distance_au * 149597870.7, 0, 0, 0, 0, 0]
    _, diag = plan.stage(0, state)
    z = (1-1j) * size / math.sqrt(2)
    admittance = conductivity/radius * z * spherical_jn(1, z, derivative=True)/spherical_jn(1, z)
    flux = .9 * 1361 / distance_au**2
    temperature = (flux / (4 * .9 * 5.670374419e-8))**.25
    boundary = 4 * .9 * 5.670374419e-8 * temperature**3
    response = boundary / (boundary + admittance)
    axial = pole * pole[0]
    equator = np.array([1.,0.,0.]) - axial
    vector = (equator * response.real - np.cross(pole, equator) * response.imag
              + axial * boundary/(boundary + conductivity/radius))
    scale = (4/9) * flux * math.pi * radius**2 / (299792458 * plan.mass_kg * 1000)
    np.testing.assert_allclose(diag["forces_km_s2"]["yarkovsky"], scale*vector,
                               rtol=1e-8, atol=abs(scale)*2e-13)


@pytest.mark.parametrize("pole,sign", [((0,0,1),1), ((0,0,-1),-1), ((1,0,0),0)])
def test_propagated_yarkovsky_circular_drift(pole, sign):
    plan = sphere_plan(pole)
    control = sphere_plan(pole, absorptivity=0)
    a = 149597870.7
    mu = plan.plan.environment.gravity.mu_km3_s2
    n = math.sqrt(mu/a**3)
    state = np.array([a,0.,0.,0.,a*n,0.])
    period = math.tau/n
    along = sphere_plan().plan.stage(0., state)[1]["forces_km_s2"]["yarkovsky"][1]
    expected = 2 * along/n * period

    def final_axis(prop, count):
        x = state.copy()
        for i in range(count):
            x = prop.propagate(x, period/count, period*i/count)
        return 1/(2/np.linalg.norm(x[:3]) - np.dot(x[3:], x[3:])/mu)

    for count in (360, 720):
        measured = final_axis(plan, count) - final_axis(control, count)
        assert abs(measured - sign * expected) < abs(expected)*2e-5


@pytest.mark.parametrize("radius", [.001, .12, 1., 6., 30., 600.])
def test_seasonal_dipole_against_complex_spherical_bessel(radius):
    from scipy.special import spherical_jn

    pole = np.array([.6, .8, 0.])
    k, density, cp = 2., 1500., 680.
    plan = sphere_plan(pole, radius=radius, conductivity=k, seasonal=True, diurnal=False).plan
    for au in (.8, 1.52):
        distance = au * 149597870.7
        n = math.sqrt(plan.environment.gravity.mu_km3_s2 / distance**3)
        state = [distance, 0, 0, 0, n*distance, 0]
        diag = plan.stage(0, state)[1]["forces_km_s2"]
        assert "yarkovsky" not in diag
        z = (1-1j) * radius * math.sqrt(density*cp*n/(2*k))
        admittance = k/radius * z * spherical_jn(1,z,derivative=True)/spherical_jn(1,z)
        flux = .9 * 1361 / au**2
        boundary = 4 * (.9*5.670374419e-8)**.25 * (flux/4)**.75
        response = boundary / (boundary + admittance)
        scale = (4/9)*flux*math.pi*radius**2/(299792458*plan.mass_kg*1000)
        expected = scale * (response.real*pole[0] + response.imag*pole[1])*pole
        np.testing.assert_allclose(diag["seasonal_yarkovsky"], expected, rtol=4e-9, atol=0)


def test_seasonal_orbital_work_and_combined_axial_accounting():
    r = 149597870.7
    reference = sphere_plan((0,1,0), seasonal=True, diurnal=False)
    n = math.sqrt(reference.plan.environment.gravity.mu_km3_s2/r**3)
    initial = np.array([r,0.,0.,0.,r*n,0.])
    perpendicular = reference.plan.stage(0., initial)[1]["forces_km_s2"]["seasonal_yarkovsky"][1]
    assert perpendicular < 0
    for pole, factor in (((0,0,1),0), ((0,1,0),1), ((0,-1,0),1), ((0,.6,.8),.36)):
        prop = sphere_plan(pole, seasonal=True, diurnal=False)
        along = prop.plan.stage(0.,initial)[1]["forces_km_s2"]["seasonal_yarkovsky"][1]
        if factor:
            assert along == pytest.approx(factor * perpendicular, rel=1e-12, abs=0.)
        else:
            assert along == 0.
        period = math.tau/n
        control = sphere_plan(pole, seasonal=True, diurnal=False, absorptivity=0)
        def final_axis(propagator, period=period):
            state = initial.copy()
            for j in range(720):
                state = propagator.propagate(state, period/720, j*period/720)
            return 1/(2/np.linalg.norm(state[:3]) - np.dot(state[3:],state[3:])/propagator.plan.environment.gravity.mu_km3_s2)
        # Along-track acceleration varies as cos²(orbital phase) for these poles.
        assert final_axis(prop)-final_axis(control) == pytest.approx(period*along/n, abs=3e-6, rel=3e-5)
    axial = sphere_plan((1,0,0), seasonal=True).plan.stage(0, initial)[1]["forces_km_s2"]
    np.testing.assert_allclose(axial["yarkovsky"], 0., atol=1e-24)
    assert axial["seasonal_yarkovsky"][0] > 0.
    with pytest.raises(ValueError, match="bound orbit"):
        prop.plan.stage(0., [r,0,0,1,0,0])


def test_yarkovsky_rejects_inapplicable_selection():
    with pytest.raises(ValueError, match="central_body=sun"):
        scenario_config_from_dict(scenario("mars", planetary={"yarkovsky": {"probe": {}}}))
    with pytest.raises(ValueError, match="unit vector"):
        sphere_plan(pole=(0,0,2))


def test_public_force_sample_projects_off_axis_srp_and_total():
    from sim.api import sample_planetary_forces

    state = [9e7, 12e7, 0., 0., 0., 30.]
    raw = scenario("sun", planetary={"srp": {"enabled": True}}, state={
        "position_inertial_km": state[:3], "velocity_inertial_km_s": state[3:]})
    cfg = scenario_config_from_dict(raw)
    j2000 = sample_planetary_forces(cfg, "probe")
    rtn = sample_planetary_forces(cfg, "probe", frame="RTN", t_s=2., state_j2000=state)
    expected = 1361/299792458 * (149597870.7/15e7)**2 * 1.3 * 2
    np.testing.assert_allclose(j2000["components"]["srp"]["force_N"], expected*np.array([.6,.8,0.]))
    np.testing.assert_allclose(rtn["components"]["srp"]["force_N"], [expected,0,0], atol=1e-18)
    np.testing.assert_allclose(rtn["total"]["force_N"],
                               np.sum([c["force_N"] for c in rtn["components"].values()], axis=0), atol=1e-12)
    assert rtn["axes"] == ["R","T","N"] and rtn["elapsed_tai_s"] == 2
    with pytest.raises(ValueError, match="noninitial"):
        sample_planetary_forces(cfg, "probe", t_s=1.)
    with pytest.raises(ValueError, match="angular momentum"):
        sample_planetary_forces(cfg, "probe", state_j2000=[1e8,0,0,1,0,0], frame="RTN")


def test_force_sampler_preserves_per_object_thermal_selection():
    from copy import deepcopy

    from sim.api import sample_planetary_forces

    raw = scenario("sun", planetary={"yarkovsky": {"probe": {
        "radius_m": 1., "conductivity_w_m_k": .0015, "specific_heat_j_kg_k": 680.,
        "rotation_period_s": 1000., "spin_axis_j2000": [0,0,1], "absorptivity": .9, "emissivity": .9,
    }}}, state={"position_inertial_km": [149597870.7,0,0], "velocity_inertial_km_s": [0,30,0]})
    raw["objects"]["probe"]["specs"]["mass_kg"] = 2000 * math.pi
    raw["objects"]["control"] = deepcopy(raw["objects"]["probe"])
    cfg = scenario_config_from_dict(raw)
    sample = sample_planetary_forces(cfg, "probe", frame="RTN")
    assert sample["components"]["yarkovsky"]["force_N"][1] == pytest.approx(1.14059838321028e-6, rel=1e-12)
    assert "yarkovsky" not in sample_planetary_forces(cfg, "control")["components"]


def _rotation_resource_document():
    return {
        "body_id": "mars",
        "frame_id": "TEST_MARS",
        "inertial_axes": "J2000",
        "source": "synthetic test frame",
        "kind": "euler_series",
        "axes": [2],
        "angles": [{"offset_deg": 0.0, "rate_deg_day": 0.0}],
        "valid_tdb_seconds": [-10.0, 10.0],
    }


@pytest.mark.parametrize(
    "change,match",
    [
        ({"kind": "unsupported"}, "Unsupported planetary rotation kind"),
        ({"axes": [1]}, "Invalid planetary rotation axes"),
        ({"angles": []}, "Invalid planetary rotation angles"),
        ({"angles": [{"offset_deg": 0.0, "rate_deg_day": "nan"}]}, "Invalid planetary rotation"),
        ({"angles": [{"offset_deg": 0.0, "rate_deg_day": "1"}]}, "Invalid planetary rotation"),
    ],
)
def test_rotation_resource_rejects_malformed_definition(tmp_path, change, match):
    from sim.dynamics.planetary.frames import rotation_resource

    document = _rotation_resource_document()
    document.update(change)
    path = tmp_path / "rotation.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=match):
        rotation_resource("mars", {"model": "resource", "data_path": str(path)})


def test_ephemeris_rejects_non_mapping_target_states(tmp_path):
    from sim.dynamics.planetary.ephemerides import prepare_ephemeris

    path = tmp_path / "ephemeris.json"
    path.write_text(
        json.dumps(
            {
                "observer_center_id": 499,
                "inertial_axes": "J2000",
                "aberration": "NONE",
                "position_units": "km",
                "velocity_units": "km/s",
                "time_scale": "TDB",
                "source": "synthetic test ephemeris",
                "tdb_seconds_past_j2000": [0.0, 1.0],
                "states_by_target_center": [],
            }
        )
    )

    class Frame:
        @staticmethod
        def elapsed_tdb_s(value):
            return float(value)

    class Body:
        center_id = 499

    with pytest.raises(ValueError, match="states_by_target_center mapping"):
        prepare_ephemeris(
            Body(), {"data_path": str(path)}, Frame(), 0.0, 1.0, {10}
        )


def test_time_coverage_rejects_nonfinite_and_invalid_intervals():
    from sim.dynamics.planetary.resources import require_time_coverage, tdb_interval

    with pytest.raises(ValueError, match="non-finite"):
        require_time_coverage("fixture", [0.0, 10.0], [0.0, float("nan")])
    with pytest.raises(ValueError, match="invalid time coverage"):
        require_time_coverage("fixture", [10.0, 0.0], [0.0, 1.0])
    assert tdb_interval(float("nan"), float("inf")) == [
        "nan seconds past J2000",
        "inf seconds past J2000",
    ]


def test_planetary_result_reads_legacy_run_metadata():
    from sim.public_api.results import SimulationResult

    result = SimulationResult(
        config=None,
        payload={
            "run": {"central_body": "mars", "origin_center_id": 499, "inertial_axes": "J2000"},
            "time_s": [0.0],
            "truth_by_object": {"a": [[4000, 0, 0, 0, 3, 0]], "b": [[4001, 0, 0, 0, 3, 0]]},
        },
    )
    absolute = result.to_records(object_id="a")[0]
    assert absolute["x_inertial_km"] == 4000
    assert absolute["origin_center_id"] == 499
    relative = result.relative_records("a", "b", frame="inertial")[0]
    assert relative["dx_inertial_km"] == -1
    assert relative["inertial_axes"] == "J2000"
    with pytest.raises(ValueError, match="frame='inertial'"):
        result.relative_state("a", "b", frame="eci")

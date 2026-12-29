"""Earth-centered optional planetary gravity. Real DE440 tables are user supplied."""

import os
import pickle
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.earth_planets import SYSTEMS, EarthPlanets, normalize_selection
from sim.dynamics.orbit.propagator import OrbitPropagator, third_body_moon_plugin, third_body_sun_plugin
from sim.ingestion import build_basic_propagation_scenario, ingest_state_vector

JD = 2459669.5
X = np.array([7000.0, 100.0, 400.0, -0.2, 7.4, 0.8])
CTX = OrbitContext(398600.4418, 300.0)
ZERO = np.zeros(3)


def raw(**options):
    packet = ingest_state_vector(object_id="sat", role="target", position=X[:3], velocity=X[3:])
    return build_basic_propagation_scenario(
        packet,
        scenario_name="test_planets",
        output_dir="outputs/test_planets",
        duration_s=600.0,
        dt_s=60.0,
        initial_jd_utc=JD,
        trajectory_only=True,
        **options,
    ).to_dict()


@pytest.mark.parametrize(
    "value", [None, True, "*", "jupiter", ["moon"], ["sun"], ["earth"], ["venus", "Venus "], ["all"], ["unknown"], [1]]
)
def test_invalid(value):
    with pytest.raises(ValueError, match="third_body_planets"):
        normalize_selection(value)


def test_selection_and_inactive():
    assert normalize_selection("all") == list(SYSTEMS)[:-1]
    assert normalize_selection(["Pluto", " VENUS "]) == ["venus", "pluto"]
    data = raw()
    baseline = scenario_config_from_dict(data)
    data["simulator"]["dynamics"]["orbit"]["third_body_planets"] = []
    with patch.object(EarthPlanets, "prepare", side_effect=AssertionError):
        assert scenario_config_from_dict(data).simulator.dynamics == baseline.simulator.dynamics
        data["simulator"]["environment"]["third_body_planets"] = ["venus"]
        with pytest.warns(UserWarning, match="does not enable"):
            scenario_config_from_dict(data)
    data["simulator"]["dynamics"]["orbit"]["third_body_planets"] = "all"
    with pytest.raises(ValueError, match="Conflicting"):
        scenario_config_from_dict(data)


def test_epoch_and_data_required(tmp_path):
    with pytest.raises(ValueError, match="coverage"):
        EarthPlanets.prepare("all", 2469807.5, 1.0, {})
    with pytest.raises(ValueError, match="leap second"):
        EarthPlanets.prepare("all", 2457754.49, 1000.0, dict(ephemeris_mode="de440"))
    with pytest.raises(ValueError, match="de440_coeff_path"):
        EarthPlanets.prepare("all", JD, 1.0, dict(ephemeris_mode="de440"))
    path = tmp_path / "bad.npz"
    np.savez(path, venus_x=np.zeros(5))
    with pytest.raises(ValueError, match="matching DE440s"):
        EarthPlanets.prepare(
            "all", JD, 1.0, dict(ephemeris_mode="de440", de440_coeff_path=path, de440_planets_path=path)
        )


@pytest.mark.parametrize(
    "nested, message",
    [({"jd_utc": JD}, "common moving DE440 epoch"), ({"jd_utc_start": JD - 1}, "matching initial epochs")],
)
def test_nested_atmosphere_epoch_cannot_split_planetary_and_lunar_clocks(nested, message):
    data = raw()
    s = data["simulator"]
    s["dynamics"]["orbit"].update(third_body_moon=True, third_body_planets=["venus"], numeric_backend="python")
    s["environment"].update(ephemeris_mode="de440", atmosphere_env=nested)
    with pytest.raises(ValueError, match=message):
        scenario_config_from_dict(data)


def test_incompatible_wheel():
    data = raw()
    data["simulator"]["dynamics"]["orbit"].update(third_body_planets="all", numeric_backend="rust")
    with (
        patch("sim.rust_orbit_backend._extension", return_value=None),
        pytest.raises(ValueError, match="matching native"),
    ):
        scenario_config_from_dict(data)


def native():
    ext = pytest.importorskip("oel_rust_orbit")
    if getattr(ext, "ONP_EARTH_PLANETS_VERSION", 0) != 1:
        pytest.skip("requires planetary ONP extension")
    return ext


@pytest.mark.parametrize("field", [
    dict(terms=[dict(n=2, m=0, c_nm=-1.08e-3)]),
    dict(degree=2, source="hpop_ggm03", normalized=False),
])
def test_native_planets_reject_unnormalized_gravity_before_preparing_tables(field):
    native()
    data = raw()
    orbit = data["simulator"]["dynamics"]["orbit"]
    orbit.update(third_body_planets="all", numeric_backend="rust", spherical_harmonics=dict(enabled=True, **field))
    with (
        patch.object(EarthPlanets, "prepare", side_effect=AssertionError("incompatible force plan")),
        pytest.raises(ValueError, match="requires supported native normalized harmonics"),
    ):
        scenario_config_from_dict(data)


def test_native_constant_tables():
    ext = native()
    zero = [-1.0, 2.0, 1.0, 0.0, 0.0, 0.0]
    body = [-1.0, 2.0, 1.0, 1e8, 0.0, 0.0]
    model = ext.ONPEarthPlanets([0.0, 1.0], [zero, zero, body])
    assert np.array_equal(model.sample(0.0, ZERO)[0][1], ZERO)
    np.testing.assert_allclose(model.sample(0.0, [1.0, 0.0, 0.0])[0][1], [2.00000003e-24, 0, 0], rtol=1e-14)
    with pytest.raises(ValueError, match="singular"):
        model.sample(0.0, [1e8, 0.0, 0.0])
    with pytest.raises(ValueError, match="coverage"):
        model.sample(2e5, ZERO)
    assert model.sample(0.0, [1.0, 0.0, 0.0])[0][1][0] > 0


@pytest.fixture
def env():
    base = Path(os.environ.get("OEL_TEST_DE440_BASE", "inputs/de440/de440_sun_moon.npz")).resolve()
    companion = Path(os.environ.get("OEL_TEST_DE440_PLANETS", "inputs/de440/de440_planets.npz")).resolve()
    if not base.is_file() or not companion.is_file():
        pytest.skip("set OEL_TEST_DE440_BASE and OEL_TEST_DE440_PLANETS to prepared DE440s files")
    return dict(ephemeris_mode="de440", jd_utc_start=JD, de440_coeff_path=str(base), de440_planets_path=str(companion))


def test_builder_roundtrip_and_drift(env, tmp_path):
    path = tmp_path / "copy.npz"
    shutil.copyfile(env["de440_planets_path"], path)
    data = raw(third_body_planets="all", de440_coeff_path=env["de440_coeff_path"], de440_planets_path=path)
    data["simulator"]["dynamics"]["orbit"]["numeric_backend"] = "python"
    cfg = scenario_config_from_dict(data)
    assert cfg.simulator.dynamics["orbit"]["third_body_planets"] == list(SYSTEMS)[:-1]
    model = EarthPlanets.prepare("all", JD, 60.0, cfg.simulator.environment)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        model.resources()


@pytest.mark.parametrize("integrator", ["rk4", "rkf78", "dopri5"])
@pytest.mark.parametrize("sun_moon", [False, True])
def test_fused_stepping_and_histories(env, integrator, sun_moon):
    native()
    f = EarthPlanets.prepare("all", JD, 600, env)
    pp = [third_body_sun_plugin, third_body_moon_plugin, f] if sun_moon else [f]
    p = OrbitPropagator(plugins=pp, integrator=integrator)
    python = OrbitPropagator(plugins=pp, integrator=integrator, numeric_backend="python")
    expected = python.propagate(X.copy(), 60.0, 0.0, ZERO, env, CTX)
    with patch.object(EarthPlanets, "__call__", side_effect=AssertionError("planet callback")):
        actual = p.propagate(X.copy(), 60.0, 0.0, ZERO, env, CTX)
        assert p.last_numeric_path == "rust_native_force_plan"
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-9)

        def history(prop):
            if integrator == "rk4":
                return prop.try_propagate_fixed_steps(X.copy(), 60.0, 10, 0.0, ZERO, env, CTX, sample_stride=1)
            states, info = prop.try_propagate_adaptive_sampled_steps(
                X.copy(), np.full(10, 60.0), range(1, 11), 0.0, ZERO, env, CTX, step_times=np.arange(10) * 60.0
            )
            assert info.shape == (10, 8) and np.all(info[:, 0] > 0)
            return states

        h = history(p)
        assert "rust_native" in p.last_numeric_path
        np.testing.assert_allclose(h[1], actual, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(history(pickle.loads(pickle.dumps(p))), h)
        off = history(OrbitPropagator(plugins=pp[:-1], integrator=integrator))
        assert np.linalg.norm(h[-1, :3] - off[-1, :3]) > 1e-10


def test_force_and_stm(env):
    native()
    from sim.estimation.relative_onp_variational import onp_relative_variational_propagate

    f = EarthPlanets.prepare(["venus", "jupiter", "pluto"], JD, 600, env)
    p = OrbitPropagator(plugins=[f])
    probe = f.native_probe()
    for t in [0.0, 600.0, 60.0, 600.0]:
        a = sum(np.array(v) for _, v in probe.sample(t, X[:3]))
        np.testing.assert_allclose(a, f(t, X, env, CTX), rtol=1e-8, atol=1e-26)

    def stm(step):
        return onp_relative_variational_propagate(
            np.array([0.1, 0.1, 0.2, 0.0, 0.0001, 0.0]),
            120.0,
            X,
            propagator=p,
            environment=env,
            context=CTX,
            perturbation_steps=step * np.array([1.0] * 3 + [0.001] * 3),
        )

    a, b = stm(0.01), stm(0.005)
    assert a.metadata["earth_planets"] == f.metadata()
    np.testing.assert_allclose(a.transition_matrix, b.transition_matrix, rtol=2e-6, atol=1e-6)


def test_native_fit_and_forecast(env, tmp_path):
    native()
    import yaml

    from sim.earth_reference import EARTH_MU_KM3_S2
    from sim.estimation.orbit_od_solver import solve_dynamics_orbit_determination
    from sim.observations import ingest_observations

    f = EarthPlanets.prepare("all", JD, 600.0, env)
    p = OrbitPropagator(plugins=[f])
    h = p.try_propagate_fixed_steps(
        X.copy(), 60.0, 10, 0.0, ZERO, env, OrbitContext(EARTH_MU_KM3_S2, 300.0), sample_stride=1
    )
    packet = ingest_observations(
        object_id="target",
        observations=[
            dict(
                time_s=i * 60.0,
                jd_utc=JD + i * 60 / 86400.0,
                position_eci_km=x[:3].tolist(),
                velocity_eci_km_s=x[3:].tolist(),
            )
            for i, x in enumerate(h)
        ],
    )
    inputs = {k: v for k, v in env.items() if k != "jd_utc_start"}
    result = solve_dynamics_orbit_determination(
        packet,
        output_dir=tmp_path / "od",
        orbit_force_model=dict(third_body_planets="all", environment=inputs),
        fit_duration_s=300.0,
        holdout_duration_s=300.0,
        dt_s=60.0,
        max_nfev=4,
        numeric_backend="rust",
        forecast_uncertainty=True,
    )
    assert result["estimation_policy"]["native_evaluation"]["selected"] == "rust_onp_force_plan_observation_context"
    assert result["solver"]["success"] and result["holdout_metrics"]["position_max_m"] < 1e-7
    for key in ("materialized_fit_config_path", "materialized_prediction_config_path"):
        cfg = yaml.safe_load(Path(result[key]).read_text())["simulator"]
        assert cfg["dynamics"]["orbit"]["third_body_planets"] == list(f.names)
        assert cfg["environment"]["de440_planets_path"] == env["de440_planets_path"]


def test_native_precision_no_planet_callback(env):
    native()
    from sim.dynamics.orbit.frames import FrameContext
    from sim.pro_perturbations.earth_radiation import EarthRadiationPressure
    from sim.pro_perturbations.ocean_tides import OceanTides
    from sim.pro_perturbations.schwarzschild import SchwarzschildAcceleration
    from sim.pro_perturbations.solid_earth_tides import SolidEarthTides

    frame = FrameContext(
        model="iau76_80_eop", jd_utc_start=JD, dut1_s=-0.0992395, dat_s=37.0, xp_arcsec=0.043546, yp_arcsec=0.424847
    )
    path = Path(__file__).resolve().parents[1] / "dynamics/orbit/data/ocean_tide_synthetic.txt"
    forces = [
        EarthRadiationPressure(frame, quadrature_order=8),
        SchwarzschildAcceleration(),
        OceanTides(frame, str(path), degree=2, order=2),
        SolidEarthTides(frame, "zero_tide"),
        EarthPlanets.prepare("all", JD, 600.0, env),
    ]
    prop = OrbitPropagator(plugins=forces)
    with patch.object(EarthPlanets, "__call__", side_effect=AssertionError("planet callback")):
        h = prop.try_propagate_fixed_steps(
            X, 10.0, 60, 0.0, ZERO, env, OrbitContext(398600.4415, 300.0, area_m2=1.0, cr=1.2), sample_stride=1
        )
    assert prop.last_numeric_path == "rust_native_force_plan_history" and h.shape == (61, 6)
    with pytest.raises(ValueError, match="epoch changed"):
        prop.propagate(X.copy(), 60.0, 0.0, ZERO, dict(env, jd_utc_start=JD + 1), CTX)
    with pytest.raises(ValueError, match="native ONP"):
        prop.propagate(X.copy(), 60.0, 0.0, ZERO, dict(env, _rust_precision_force_plan_disabled=True), CTX)

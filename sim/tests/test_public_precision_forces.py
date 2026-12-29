"""Public precision force construction and synthetic-data smoke contracts."""

import builtins
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim import ScenarioArtifact
from sim.config import scenario_config_from_dict
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.frames import FrameContext
from sim.pro_perturbations.earth_radiation import EarthRadiationPressure
from sim.pro_perturbations.ocean_tides import OceanTides
from sim.pro_perturbations.schwarzschild import SchwarzschildAcceleration
from sim.pro_perturbations.solid_earth_tides import SolidEarthTides
from sim.runtime.satellite_factory import _build_orbit_propagator

ROOT = Path(__file__).resolve().parents[2]


def test_public_forces_do_not_request_entitlement(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("public force requested a Pro entitlement")

    # The private runtime loads licensing; the generated public tree excludes it.
    # Exercise construction and evaluation in both, instrumenting it when present.
    licensing = sys.modules.get("sim.licensing.features")
    if licensing is not None:
        monkeypatch.setattr(licensing, "require_pro_feature", deny)
    frames = FrameContext(
        model="iau76_80_eop",
        jd_utc_start=2459669.5,
        dut1_s=-0.0992395,
        dat_s=37.0,
        xp_arcsec=0.043546,
        yp_arcsec=0.424847,
    )
    forces = [
        EarthRadiationPressure(frames),
        SchwarzschildAcceleration(),
        SolidEarthTides(frames, "tide_free"),
        OceanTides(frames, str(ROOT / "sim/dynamics/orbit/data/ocean_tide_synthetic.txt"), degree=2, order=2),
    ]
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    env = {"ephemeris_mode": "analytic_enhanced", "jd_utc_start": 2459669.5}
    ctx = OrbitContext(398600.4418, 300.0, area_m2=4.0, cr=1.2)
    for force in forces:
        acceleration = force(0.0, state, env, ctx)
        assert acceleration.shape == (3,)
        assert np.all(np.isfinite(acceleration))
        assert np.linalg.norm(acceleration) > 0


def test_public_demo_builds_all_four_forces_and_preserves_disabled_path():
    raw = yaml.safe_load((ROOT / "configs/precision_forces_demo.yaml").read_text())
    raw["simulator"]["dynamics"]["orbit"]["ocean_tides"]["coeff_path"] = str(
        ROOT / "sim/dynamics/orbit/data/ocean_tide_synthetic.txt"
    )
    cfg = scenario_config_from_dict(raw)
    assert cfg.simulator.dynamics["orbit"]["numeric_backend"] == "rust"
    prop = _build_orbit_propagator(cfg)
    assert prop.numeric_backend == "rust"
    assert {type(f).__name__ for f in prop.plugins} == {
        "EarthRadiationPressure",
        "SchwarzschildAcceleration",
        "SolidEarthTides",
        "OceanTides",
    }
    orbit = raw["simulator"]["dynamics"]["orbit"]
    for key in ("earth_radiation", "schwarzschild", "solid_earth_tides", "ocean_tides"):
        orbit[key]["enabled"] = False
    disabled = _build_orbit_propagator(scenario_config_from_dict(raw))
    assert disabled.plugins == []


def test_public_ocean_coefficients_resolve_from_external_scenario(tmp_path, monkeypatch):
    scenario_dir = tmp_path / "scenario"
    scenario_dir.mkdir()
    coefficients = scenario_dir / "ocean_coefficients.txt"
    shutil.copyfile(ROOT / "sim/dynamics/orbit/data/ocean_tide_synthetic.txt", coefficients)
    raw = yaml.safe_load((ROOT / "configs/precision_forces_demo.yaml").read_text())
    raw["simulator"]["dynamics"]["orbit"]["ocean_tides"]["coeff_path"] = coefficients.name
    scenario_path = scenario_dir / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    artifact = ScenarioArtifact.from_yaml(scenario_path)
    saved = artifact.write(scenario_dir / "exported.yaml")
    for config in (artifact.to_config(), ScenarioArtifact.from_yaml(saved).to_config()):
        orbit = config.to_dict()["simulator"]["dynamics"]["orbit"]
        assert orbit["ocean_tides"]["coeff_path"] == str(coefficients.resolve())
        propagator = _build_orbit_propagator(config.to_scenario_config())
        assert any(isinstance(plugin, OceanTides) for plugin in propagator.plugins)


def _load_precision_adapter():
    path = ROOT / "sim/dynamics/orbit/rust_precision_force_plan.py"
    spec = importlib.util.spec_from_file_location("_precision_adapter_boundary_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failure", [
    ModuleNotFoundError("missing ECOM module", name="sim.pro_perturbations.ecom"),
    ModuleNotFoundError("missing internal ECOM dependency", name="missing_ecom_dependency"),
    ImportError("broken internal ECOM import"),
])
def test_precision_adapter_does_not_hide_ecom_import_failures(monkeypatch, failure):
    original_import = builtins.__import__

    def broken_ecom(name, *args, **kwargs):
        if name == "sim.pro_perturbations.ecom":
            raise failure
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_ecom)
    with pytest.raises(type(failure), match=str(failure)) as caught:
        _load_precision_adapter()
    assert caught.value is failure


def test_manual_tides_use_supplied_dat_for_tt():
    from sim.dynamics.orbit.frames import frame_context_from_mapping

    settings = dict(
        model="iau76_80_eop", jd_utc_start=2451545.0, dut1_s=0.1, dat_s=32.0, xp_arcsec=0.2, yp_arcsec=0.3
    )
    direct = FrameContext(**settings)
    mapped = frame_context_from_mapping(settings)
    assert direct.metadata()["tt_minus_utc_s"] == pytest.approx(64.184)

    state = np.array([7000.0, 100.0, 400.0, -0.2, 7.4, 0.8])
    ctx = OrbitContext(398600.4418, 300.0)
    env = {
        "jd_utc_start": settings["jd_utc_start"],
        "sun_pos_eci_km": np.array([1.49e8, 2e6, -1e6]),
        "moon_pos_eci_km": np.array([3.7e5, -8e4, 3e4]),
    }

    def tides(frame):
        return (
            SolidEarthTides(frame, "tide_free"),
            OceanTides(frame, str(ROOT / "sim/dynamics/orbit/data/ocean_tide_synthetic.txt"), degree=2, order=2),
        )

    for actual, expected in zip(tides(direct), tides(mapped)):
        np.testing.assert_array_equal(actual(0.0, state, env, ctx), expected(0.0, state, env, ctx))

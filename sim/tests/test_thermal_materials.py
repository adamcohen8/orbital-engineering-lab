"""Non-ablating fixed-mass nodes in spacecraft and launch-vehicle resource histories."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.linalg import expm
from scipy.optimize import brentq

from sim.api import SimulationConfig, SimulationSession
from sim.core.models import StateTruth
from sim.review.slice import create_review_slice, query_review_slice
from sim.spacecraft_resources import SpacecraftResources
from sim.spacecraft_resources.entry import demo_specs
from sim.tests.test_spacecraft_resources import ENV, advance, truth


def example():
    return yaml.safe_load(Path("configs/thermal_material_pulse.yaml").read_text())


def material_specs():
    return example()["objects"]["launch_vehicle"]["specs"]


def test_native_material_balance_reports_terms_and_initial_slope():
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "resource_thermal_balance_bytes"):
        pytest.skip("variable thermal balance kernel unavailable")
    from sim.rust_spacecraft_backend import thermal_material_balance

    previous = np.array([300.0, 290.0])
    temperature = np.array([301.0, 291.0])
    incoming = np.array([20.0, 0.0])
    capacity = np.array([100.0, 200.0])
    laplacian = np.array([[1.0, -1.0], [-1.0, 1.0]])
    emission = np.zeros(2)
    initial_capacity = np.array([90.0, 180.0])
    initial_laplacian = 2.0 * laplacian
    residual, conducted, radiated, stored, slope, total = thermal_material_balance(
        previous,
        temperature,
        incoming,
        capacity,
        laplacian,
        emission,
        initial_capacity,
        initial_laplacian,
        10.0,
    )
    np.testing.assert_array_equal(residual, [0.0, 10.0])
    np.testing.assert_array_equal(conducted, [-10.0, 10.0])
    np.testing.assert_array_equal(radiated, [0.0, 0.0])
    np.testing.assert_array_equal(stored, [10.0, 20.0])
    np.testing.assert_array_equal(slope, [11.0, 20.0])
    assert total == -10.0


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_property_integral_and_short_pulse(backend):
    specs = material_specs()
    specs["numeric_backend"] = backend
    network = specs["thermal"]["network"]
    cp = [{"temperature_k": t, "value": v} for t, v in ((290, 30), (310, 50), (330, 110))]
    network["materials"]["housing_alloy"]["specific_heat_j_kg_k"] = cp
    network["nodes"] = network["nodes"][:1]
    network["links"] = []
    face = network["surfaces"][0]
    face.update(
        infrared_emissivity=0,
        applied_flux_schedule=[
            {"time_s": 0.25, "flux_w_m2": 9000},
            {"time_s": 0.75, "flux_w_m2": 0},
        ],
    )
    network["surfaces"] = [face]
    model = SpacecraftResources.from_specs(specs)
    state = advance(model, h=1).resource_state
    # Applied energy = 90 J. First 10 K stores 45 J, then cp increases by 3 J/kg/K per K.
    expected = 310 + brentq(lambda delta: 0.1 * (50 * delta + 1.5 * delta**2) - 45, 0, 20)
    assert state["temperature_k"] == pytest.approx(expected, abs=1e-9)
    assert state["applied_heat_energy_j"] == pytest.approx(90)
    assert state["applied_heat_w"] == 0
    assert state["thermal_node.housing.peak_time_s"] == 0.75
    assert abs(state["thermal_balance_residual_w"]) < 1e-8

    face["applied_flux_schedule"][0]["flux_w_m2"] *= 10
    with pytest.raises(ValueError, match="housing material housing_alloy outside property table.*0.75 s"):
        advance(SpacecraftResources.from_specs(specs), h=1)


def test_two_material_joint_against_exact_matrix_exponential():
    specs = material_specs()
    network = specs["thermal"]["network"]
    network["surfaces"] = []
    network["nodes"] = network["nodes"][:2]
    network["nodes"][0]["initial_temperature_k"] = 340
    contact = 0.1
    network["links"] = [dict(network["links"][0], contact_resistance_k_w=contact)]
    capacities = np.array([90.0, 24.0])
    conductance = 1 / (0.002 / (150 * 0.01) + 0.001 / 0.01 + contact)
    matrix = conductance * np.array([[-1.0, 1.0], [1.0, -1.0]]) / capacities[:, None]
    initial = np.array([340.0, 300.0])
    expected = expm(matrix * 10) @ initial
    # Equivalent fixed lumped network must reproduce every step.
    constant = deepcopy(specs)
    fixed = constant["thermal"]["network"]
    del fixed["materials"]
    for node, capacity in zip(fixed["nodes"], capacities):
        node.pop("material")
        node.pop("mass_kg", None)
        node.pop("volume_m3", None)
        node["heat_capacity_j_k"] = float(capacity)
    fixed["links"] = [{"from": "housing", "to": "spacer", "conductance_w_k": conductance}]
    errors = []
    for step in (1.0, 0.5, 0.25):
        mat, legacy = map(SpacecraftResources.from_specs, (specs, constant))
        a = b = None
        for _ in range(round(10 / step)):
            a, b = advance(mat, a, step), advance(legacy, b, step)
        keys = ["thermal_node.housing.temperature_k", "thermal_node.spacer.temperature_k"]
        observed = np.array([a.resource_state[k] for k in keys])
        np.testing.assert_allclose(observed, [b.resource_state[k] for k in keys], atol=1e-10, rtol=0)
        assert capacities @ (observed - initial) == pytest.approx(0, abs=1e-8)
        errors.append(np.max(abs(observed - expected)))
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_slab_transient_converges_to_insulated_fourier_mode():
    # Cell-averaged cosine temperature profile in an insulated uniform solid.
    # The fundamental mode decays exactly as exp(-pi^2 * diffusivity * t / L^2).
    errors = []
    for count in (4, 8, 16):
        specs = material_specs()
        network = specs["thermal"]["network"]
        length, density, specific_heat, conductivity = 0.1, 1000.0, 500.0, 25.0
        width = length / count
        coords = np.arange(count + 1) / count
        initial = 20 * np.diff(np.sin(np.pi * coords)) * count / np.pi
        network["materials"] = {
            "sample": {
                "density_kg_m3": density,
                "specific_heat_j_kg_k": specific_heat,
                "conductivity_w_m_k": conductivity,
            }
        }
        network["nodes"] = [
            {"id": f"cell{i}", "volume_m3": width, "material": "sample", "initial_temperature_k": 300 + v}
            for i, v in enumerate(initial)
        ]
        network["links"] = [
            {
                "from": f"cell{i}",
                "to": f"cell{i + 1}",
                "area_m2": 1.0,
                "from_distance_m": width / 2,
                "to_distance_m": width / 2,
            }
            for i in range(count - 1)
        ]
        network["surfaces"] = []
        model = SpacecraftResources.from_specs(specs)
        state = None
        steps = count**2
        for _ in range(steps):
            state = advance(model, state, 10 / steps)
        expected = 300 + initial * np.exp(-(np.pi**2) * conductivity * 10 / (density * specific_heat * length**2))
        actual = [state.resource_state[f"thermal_node.cell{i}.temperature_k"] for i in range(count)]
        assert np.isfinite(actual).all(), actual
        errors.append(np.max(abs(actual - expected)))
    assert errors[2] < 0.3 * errors[1] < 0.3**2 * errors[0]
    assert errors[2] < 0.04


@pytest.mark.parametrize("kind", ["satellite", "rocket"])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_flight_api_and_saved_outputs(kind, backend, tmp_path):
    doc = example()
    obj = doc["objects"].pop("launch_vehicle")
    doc["objects"]["vehicle"] = obj
    obj["specs"]["numeric_backend"] = backend
    if kind == "satellite":
        obj["kind"] = kind
        obj["runtime_profile"] = "trajectory_only"
        obj["specs"].pop("preset_stack")
        obj["initial_state"] = {"position_eci_km": [7000, 0, 0], "velocity_eci_km_s": [0, 7.5, 0]}
    del doc["simulator"]["duration_s"]
    doc["simulator"].update(end_jd_utc=doc["simulator"]["initial_jd_utc"] + 19.5 / 86400, dt_s=3)
    doc["outputs"]["output_dir"] = str(tmp_path)
    result = SimulationSession(SimulationConfig.from_dict(doc)).run()
    json_rows = json.loads((tmp_path / "spacecraft_resources.json").read_text())["objects"]["vehicle"]
    with (tmp_path / "spacecraft_resources.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    db = result.review()
    faces = db.query(
        "SELECT time_s, applied_heat_w, applied_heat_energy_j FROM spacecraft_thermal_faces "
        "WHERE object_id='vehicle' AND face_id='heater' ORDER BY time_s"
    ).rows
    peaks = db.query(
        "SELECT time_s, peak_temperature_k, peak_time_s FROM spacecraft_thermal_nodes WHERE node_id='housing' ORDER BY time_s"
    ).rows
    assert len(faces) == len(peaks) == len(csv_rows) == len(json_rows)
    assert peaks[0]["peak_time_s"] == peaks[0]["time_s"] == 0
    for saved, row, face in zip(json_rows, csv_rows, faces):
        energy_key = "thermal_face.heater.applied_heat_energy_j"
        assert float(row[energy_key]) == saved[energy_key] == face["applied_heat_energy_j"]
        heated_seconds = max(0.0, min(face["time_s"], 12.75) - 1.25)
        assert face["applied_heat_energy_j"] == pytest.approx(90.0 * heated_seconds)
    assert peaks[-1]["peak_time_s"] == pytest.approx(12.75)
    for saved, row, peak, face in zip(json_rows[1:], csv_rows[1:], peaks[1:], faces[1:]):
        assert (
            float(row["thermal_node.housing.peak_temperature_k"])
            == saved["thermal_node.housing.peak_temperature_k"]
            == peak["peak_temperature_k"]
        )
        assert (
            float(row["thermal_face.heater.applied_heat_w"])
            == saved["thermal_face.heater.applied_heat_w"]
            == face["applied_heat_w"]
        )
        assert abs(saved["thermal_balance_residual_w"]) < 1e-7
    assert json_rows[-1]["applied_heat_energy_j"] == pytest.approx(1035)
    sliced = tmp_path / "heater_slice"
    create_review_slice(tmp_path, sliced, start_s=6, end_s=9, object_ids=["vehicle"], families=["state"])
    values = query_review_slice(sliced, "SELECT applied_heat_energy_j FROM spacecraft_thermal_faces "
                                "WHERE face_id='heater' ORDER BY time_s").rows
    assert [row["applied_heat_energy_j"] for row in values] == pytest.approx([427.5, 697.5])


@pytest.mark.parametrize(
    "change",
    [
        lambda net: net["nodes"][0].update(material="unknown"),
        lambda net: net["nodes"][0].update(mass_kg=1e308),
        lambda net: net["nodes"][0].update(heat_capacity_j_k=80),
        lambda net: net["nodes"][0].update(volume_m3=0.01),
        lambda net: net["materials"]["spacer"].pop("density_kg_m3"),
        lambda net: net["links"][0].update(conductance_w_k=1),
        lambda net: net["surfaces"][1].update(id="heater"),
        lambda net: net["surfaces"][0]["applied_flux_schedule"].reverse(),
        lambda net: net["materials"]["spacer"].update(conductivity_w_m_k=-1),
    ],
)
def test_invalid_material_inputs(change):
    specs = material_specs()
    change(specs["thermal"]["network"])
    with pytest.raises(ValueError):
        SpacecraftResources.from_specs(specs)


def test_variable_conductivity_transient_against_independent_ode():
    from scipy.integrate import solve_ivp

    specs = material_specs()
    network = specs["thermal"]["network"]
    network["nodes"] = network["nodes"][:2]
    network["links"] = network["links"][:1]
    network["surfaces"] = []
    network["nodes"][0]["initial_temperature_k"] = 350
    network["materials"]["spacer"]["conductivity_w_m_k"] = [
        {"temperature_k": 250, "value": 0.5},
        {"temperature_k": 400, "value": 2.0},
    ]

    def derivative(_, temp):
        k = 0.5 + (temp[1] - 250) * 0.01
        resistance = (0.002 / 150 + 0.001 / k) / 0.01
        watts = (temp[0] - temp[1]) / resistance
        return [-watts / 90, watts / 24]

    expected = solve_ivp(derivative, [0, 3], [350, 300], method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    errors = []
    for dt in (0.25, 0.125, 0.0625):
        model = SpacecraftResources.from_specs(specs)
        state = None
        for _ in range(round(3 / dt)):
            state = advance(model, state, dt)
        row = state.resource_state
        observed = [row["thermal_node.housing.temperature_k"], row["thermal_node.spacer.temperature_k"]]
        assert abs(row["thermal_balance_residual_w"]) < 1e-7
        assert np.isfinite(observed).all(), observed
        errors.append(np.max(abs(observed - expected)))
    assert errors[-1] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_rocket_heater_on_pad_preserves_state_and_mechanics(tmp_path):
    from sim.config import scenario_config_from_dict
    from sim.single_run import _SingleRunEngine

    doc = example()
    doc["outputs"]["output_dir"] = str(tmp_path)
    doc["simulator"].update(duration_s=18, dt_s=1)
    baseline = deepcopy(doc)
    del baseline["objects"]["launch_vehicle"]["specs"]["thermal"]
    engines = [_SingleRunEngine(scenario_config_from_dict(d)) for d in (doc, baseline)]
    for engine in engines:
        engine._run_agent_decision = lambda ctx: {"launch_authorized": ctx.t_s >= 4}
        while not engine.done:
            engine.step()
    actual, reference = [engine.build_run_payload() for engine in engines]
    np.testing.assert_array_equal(
        actual["truth_by_object"]["launch_vehicle"], reference["truth_by_object"]["launch_vehicle"]
    )
    rows = actual["spacecraft_resources"]["launch_vehicle"]
    assert rows[4]["applied_heat_energy_j"] == pytest.approx((4 - 1.25) * 90)
    assert rows[-1]["applied_heat_energy_j"] == pytest.approx(1035)


def test_copper_coupon_half_rise_against_flash_experiment(record_property):
    """Parker et al. (1961), DOI 10.1063/1.1728417, Eq. 7 and Tables I–II.

    Compare a normalized timing observable. Independent handbook properties
    come from the paper's "other sources" columns. The authors give 5 percent
    measurement precision. Use 5 percent as the comparison tolerance and
    separately require sub-percent numerical refinement.
    """
    length = 0.00312
    area = 0.019**2
    density = 8960.0
    cp = 0.092 * 4184.0
    conductivity = 0.92 * 418.4
    initial = 295.15
    # The half-rise diffusivity was reported to three significant figures;
    # reconstruct the corresponding measured time with the authors' Eq. 7.
    observed = 1.38 * length**2 / (np.pi**2 * 1.15e-4)
    results = []
    for count, dt in [(16, 5e-5), (32, 2.5e-5)]:
        width = length / count
        # An ideal short pulse normalized to a 1 K asymptotic rise. Pulse
        # amplitude cancels from this linear half-rise timing comparison.
        pulse_s = 1e-5
        face = {
            "id": "heater",
            "node": "cell0",
            "area_m2": area,
            "normal_body": [1, 0, 0],
            "solar_absorptivity": 0,
            "infrared_emissivity": 0,
            "applied_flux_schedule": [
                {"time_s": 0, "flux_w_m2": density * cp * length / pulse_s},
                {"time_s": pulse_s, "flux_w_m2": 0},
            ],
        }
        network = {
            "materials": {
                "copper": {"density_kg_m3": density, "specific_heat_j_kg_k": cp, "conductivity_w_m_k": conductivity}
            },
            "nodes": [
                {"id": f"cell{i}", "volume_m3": area * width, "material": "copper", "initial_temperature_k": initial}
                for i in range(count)
            ],
            "links": [
                {
                    "from": f"cell{i}",
                    "to": f"cell{i + 1}",
                    "area_m2": area,
                    "from_distance_m": width / 2,
                    "to_distance_m": width / 2,
                }
                for i in range(count - 1)
            ],
            "surfaces": [face],
        }
        model = SpacecraftResources.from_specs({"thermal": {"enabled": True, "network": network}})
        state = None
        back = f"thermal_node.cell{count - 1}.temperature_k"
        target = initial + 0.5
        previous = initial
        for _ in range(round(0.025 / dt)):
            state = advance(model, state, dt)
            current = state.resource_state[back]
            if current >= target:
                time = state.t_s - dt + dt * (target - previous) / (current - previous)
                results.append(time)
                break
            previous = current
    assert len(results) == 2
    assert results[1] == pytest.approx(results[0], rel=0.01)
    assert results[1] == pytest.approx(observed, rel=0.05), (results, observed)
    record_property("reference_half_rise_ms", observed * 1000)
    record_property("coarse_half_rise_ms", results[0] * 1000)
    record_property("refined_half_rise_ms", results[1] * 1000)


def test_two_heaters_on_one_node_and_unheated_face():
    specs = material_specs()
    network = specs["thermal"]["network"]
    first = network["surfaces"][0]
    second = dict(first, id="aux", area_m2=0.01, applied_flux_schedule=[{"time_s": 0, "flux_w_m2": 500}])
    network["surfaces"].append(second)
    state = advance(SpacecraftResources.from_specs(specs), h=2).resource_state
    assert state["thermal_face.heater.applied_heat_w"] == pytest.approx(90)
    assert state["thermal_face.aux.applied_heat_w"] == pytest.approx(5)
    assert state["thermal_face.heater.applied_heat_energy_j"] == pytest.approx(90 * 0.75)
    assert state["thermal_face.aux.applied_heat_energy_j"] == pytest.approx(5 * 2)
    assert state["thermal_node.housing.applied_heat_w"] == pytest.approx(95)
    assert state["thermal_node.mount.applied_heat_w"] == 0
    assert state["applied_heat_energy_j"] == pytest.approx(90 * 0.75 + 5 * 2)
    assert abs(state["thermal_balance_residual_w"]) < 1e-7


def test_distributed_entry_tps_conserves_heat_and_records_regime():
    specs = {
        "numeric_backend": "python",
        "aero": {"drag_area_m2": 2.0, "cd": 0.9, "cl": 1.0, "nose_radius_m": 0.5},
        "thermal": demo_specs(),
    }
    model = SpacecraftResources.from_specs(
        specs,
        dynamics={"aerodynamic_heating": {"enabled": True}, "orbit": {"drag": True}},
    )
    r = np.array([6478.0, 0.0, 0.0])
    v = np.array([7.8, 0.0, 0.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    start = StateTruth(r, v, q, np.zeros(3), 100.0, 0.0, model.initial_state(0.0))
    end = StateTruth(r, v, q, np.zeros(3), 100.0, 1.0, None)
    environment = {
        "atmosphere_model": "exponential",
        "exponential_reference_density_kg_m3": 1.0e-5,
        "exponential_reference_altitude_km": 100.0,
        "exponential_scale_height_km": 7.0,
        "sun_pos_eci_km": np.array([149597870.7, 0.0, 0.0]),
    }
    end.resource_state = model.advance(start, end, environment, 1.0)
    state = end.resource_state
    face_energy = sum(
        value for key, value in state.items() if key.startswith("thermal_face.") and key.endswith(".atmospheric_heat_energy_j")
    )
    assert state["atmospheric_heat_regime"] == "hypersonic"
    assert state["atmospheric_heat_w"] > 0.0
    assert 0.0 < state["atmospheric_heat_capture_fraction"] < 1.0
    assert face_energy == pytest.approx(state["atmospheric_heat_energy_j"], rel=1e-12)
    assert state["thermal_face.nose.atmospheric_heat_w"] > state["thermal_face.windward.atmospheric_heat_w"]
    assert abs(state["thermal_balance_residual_w"]) < 1e-7


def test_resume_preserves_unknown_face_energy_from_older_state():
    model = SpacecraftResources.from_specs(material_specs())
    before = advance(model, h=2)
    del before.resource_state["thermal_face.heater.applied_heat_energy_j"]
    after = advance(model, before, h=1).resource_state
    assert "thermal_face.heater.applied_heat_energy_j" not in after
    assert after["applied_heat_energy_j"] == pytest.approx(90 * 1.75)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("shadow_model", ["conical", "cylindrical", "conical_ellipsoid"])
def test_pad_illumination_uses_local_day_and_night(backend, shadow_model):
    specs = material_specs()
    specs["numeric_backend"] = backend
    specs["thermal"]["solar_irradiance_w_m2"] = 1361
    specs["thermal"]["network"]["surfaces"][0]["solar_absorptivity"] = 1
    model = SpacecraftResources.from_specs(specs, ground_capable=True)
    for x, sunlight in [(6370, 1), (-6370, 0)]:
        start = truth(x)
        end = start.copy()
        end.t_s += 1
        row = model.advance(start, end, dict(ENV, srp_shadow_model=shadow_model), 1)
        assert row["sunlit_fraction"] == sunlight
        assert row["solar_heat_w"] == pytest.approx(0.02 * row["solar_irradiance_w_m2"])
        assert (row["solar_heat_w"] > 0) == bool(sunlight)


def test_decreasing_specific_heat_conserves_an_in_range_heat_pulse():
    specs = material_specs()
    network = specs["thermal"]["network"]
    network["materials"]["housing_alloy"]["specific_heat_j_kg_k"] = [
        {"temperature_k": 300, "value": 1000}, {"temperature_k": 400, "value": 100},
    ]
    network.update(links=[], surfaces=[], nodes=[
        dict(id="part", material="housing_alloy", mass_kg=1, initial_temperature_k=300, internal_heat_w=54600)
    ])
    row = advance(SpacecraftResources.from_specs(specs), h=1).resource_state
    delta = brentq(lambda d: 1000 * d - 4.5 * d**2 - 54600, 0, 100)
    assert row["temperature_k"] == pytest.approx(300 + delta, abs=1e-9)
    assert abs(row["thermal_balance_residual_w"]) < 1e-7


def test_history_memory_preflight_counts_scheduled_faces():
    from sim.config import scenario_config_from_dict
    from sim.resource_limits import estimate_history_memory_from_config

    doc = example()
    before = estimate_history_memory_from_config(scenario_config_from_dict(deepcopy(doc)))
    faces = doc["objects"]["launch_vehicle"]["specs"]["thermal"]["network"]["surfaces"]
    faces.append(dict(faces[0], id="aux_heater"))
    after = estimate_history_memory_from_config(scenario_config_from_dict(doc))
    assert after.estimated_peak_bytes - before.estimated_peak_bytes >= 672 * before.samples


def test_property_mean_matches_segment_quadrature_bitwise():
    from sim.spacecraft_resources.materials import Property

    prop = Property([
        {"temperature_k": t, "value": v}
        for t, v in ((100.0, 700.3), (250.0, 450.7), (500.0, 1099.9), (1000.0, 701.1))
    ])
    probes = np.array([
        50.0, 75.0, 100.0, 132.7, np.nextafter(250.0, 0.0), 250.0,
        np.nextafter(250.0, np.inf), 380.1, 500.0, 1000.0, 1025.0, 1200.0,
    ])
    for start in probes:
        for end in probes:
            lo, hi = sorted((start, end))
            if lo == hi:
                expected = prop.at(lo)
            else:
                interior = prop.temperatures[(prop.temperatures > lo) & (prop.temperatures < hi)]
                points = np.r_[lo, interior, hi]
                values = np.interp(points, prop.temperatures, prop.values)
                expected = np.dot(np.diff(points) / (hi - lo), 0.5 * values[:-1] + 0.5 * values[1:])
            assert prop.mean(start, end).hex() == float(expected).hex()
            assert prop.mean(float(start), float(end)).hex() == float(expected).hex()


def test_thermal_solver_reuses_unchanged_node_properties_within_one_solve(monkeypatch):
    from scipy import optimize

    from sim.spacecraft_resources.materials import Property

    specs = {
        "numeric_backend": "python",
        "aero": {"drag_area_m2": 2.0, "cd": 0.9, "cl": 1.0, "nose_radius_m": 0.5},
        "thermal": demo_specs(),
    }
    network = SpacecraftResources.from_specs(
        specs, dynamics={"aerodynamic_heating": {"enabled": True}, "orbit": {"drag": True}}
    ).network
    original_root, original_mean = optimize.root, Property.mean
    calls = []

    def count_mean(prop, start, end):
        calls.append((prop, start, end))
        return original_mean(prop, start, end)

    def probe_root(residual, initial, **kwargs):
        trial = initial + 1.0
        calls.clear()
        first = residual(trial)
        assert len(calls) == len(network.materials.components)
        calls.clear()
        np.testing.assert_array_equal(residual(trial.copy()), first)
        assert not calls
        trial[0] = np.nextafter(trial[0], np.inf)
        residual(trial)
        assert len(calls) == 1
        return original_root(residual, initial, **kwargs)

    initial = network.initial.copy()
    watts = np.full_like(initial, 75.0)
    reference = network._advance_temperatures(initial, watts, 0.5, 0.5)
    monkeypatch.setattr(Property, "mean", count_mean)
    monkeypatch.setattr(optimize, "root", probe_root)
    for _ in range(2):
        actual = network._advance_temperatures(initial, watts, 0.5, 0.5)
        for observed, expected in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(observed, expected)

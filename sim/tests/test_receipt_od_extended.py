"""Contract and owner-parity tests for the v1.6 extended OD receipt adapter."""

import json
from pathlib import Path

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
from sim.dynamics.orbit.sgp4 import sgp4_propagate_teme
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.estimation import CartesianEstimate, PlanetaryONP
from sim.estimation.cislunar_od import CislunarCR3BP, CislunarSensor, generate_cislunar_observations
from sim.estimation.heliocentric_od import (
    SUN_FRAME,
    HeliocentricEndpoint,
    HeliocentricObservation,
    predict_heliocentric_observation,
)
from sim.estimation.mars_od import generate_mars_observations, mars_od_model, synthetic_earth_station_site
from sim.observations import ingest_observations
from sim.receipts.od_extended import METHODS, SCHEMA, _earth_partition, run, validate


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    return path


def test_extended_evidence_preserves_numbers_and_rejects_nonfinite_values():
    from sim.receipts.od_extended import _json_safe

    record = {"epoch": 1.5, "state": np.array([0.5, 7000.0]), "metric": np.float32(0.25)}
    decoded = json.loads(json.dumps(_json_safe(record), allow_nan=False))
    assert decoded == {"epoch": 1.5, "state": [0.5, 7000.0], "metric": 0.25}
    for bad in (float("nan"), float("inf"), np.array([-np.inf])):
        with pytest.raises(ValueError, match="non-finite"):
            _json_safe({"metric": bad})


def test_methods_are_unique_and_validation_is_non_executing(tmp_path):
    assert METHODS == tuple(dict.fromkeys(METHODS))
    source = _write(tmp_path / "observations.json", {"observations": [{"time_s": 0.0}]})
    validate("mars_batch", {"initial_state": [5000.0, 0.0, 100.0, 0.0, 2.85, 0.05]}, {"observations": source})
    try:
        validate("mars_batch", {"method": "mars_batch"}, {"observations": source})
    except ValueError as exc:
        assert "method" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("settings.method must be rejected")


def test_validation_rejects_unknown_observation_partition(tmp_path):
    source = _write(
        tmp_path / "observations.json",
        {"observations": [{"time_s": 0.0, "partition": "not-a-partition"}]},
    )
    with pytest.raises(ValueError, match="partition"):
        validate(
            "mars_batch",
            {"initial_state": [5000.0, 0.0, 100.0, 0.0, 2.85, 0.05]},
            {"observations": source},
        )


def _mars_fixture(tmp_path: Path):
    state = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])
    model = mars_od_model(duration_s=1000.0, initial_state=state)
    site = synthetic_earth_station_site(coverage_s=(0.0, 1000.0))
    observations = generate_mars_observations(
        model,
        state,
        [site],
        (200.0, 350.0, 500.0, 650.0, 800.0),
        kinds=("range",),
        sigmas={"range": 0.02},
        add_noise=False,
    )
    rows = []
    for index, row in enumerate(observations):
        item = row.to_dict()
        item["partition"] = "holdout" if index == len(observations) - 1 else "fit"
        rows.append(item)
    source = _write(tmp_path / "mars_observations.json", {"observations": rows})
    settings = {
        "model": {"duration_s": 1000.0},
        "initial_state": state.tolist(),
        "prior": {
            "state": (state + np.array([0.1, -0.1, 0.1, 1.0e-4, -1.0e-4, 1.0e-4])).tolist(),
            "covariance": np.diag([0.5**2] * 3 + [5.0e-4**2] * 3).tolist(),
        },
        "sites": [{"name": site.name, "kind": "earth_station"}],
        "max_nfev": 6,
    }
    return source, settings


def test_mars_batch_and_sequential_emit_common_covariance_holdout(tmp_path):
    source, settings = _mars_fixture(tmp_path)
    batch = run("mars_batch", settings, {"observations": source}, tmp_path / "mars_batch")
    sequential = run("mars_sequential", settings, {"observations": source}, tmp_path / "mars_sequential")
    for result in (batch, sequential):
        assert result["schema"] == SCHEMA
        assert result["status"] == "completed"
        assert result["model"]["frame"] == "Mars/J2000/TAI"
        assert result["covariance"]["mathematically_valid"]
        assert result["holdout"]["status"] == "evaluated"
        assert result["sources"]["observations"]["sha256"]
        assert (
            tmp_path / ("mars_batch" if result is batch else "mars_sequential") / "od_extended_result.json"
        ).is_file()


def _heliocentric_fixture(tmp_path: Path):
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    raw = {
        "scenario_name": "od_extended_heliocentric_test",
        "objects": {
            "probe": {
                "kind": "satellite",
                "specs": {"mass_kg": 100.0, "cd": 0.0, "drag_area_m2": 0.0, "cr": 0.0, "srp_area_m2": 0.0},
                "initial_state": {
                    "position_inertial_km": state[:3].tolist(),
                    "velocity_inertial_km_s": state[3:].tolist(),
                },
            }
        },
        "simulator": {
            "central_body": "sun",
            "initial_jd_utc": 2457065.5,
            "duration_s": 1000.0,
            "dt_s": 10.0,
            "planetary": {"gravity": {"model": "point_mass"}},
            "dynamics": {"orbit": {"integrator": "rkf78"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }
    model = PlanetaryONP(scenario_config_from_dict(raw), "probe")
    endpoint_state = np.array([140_000_000.0, 2_000_000.0, 0.0, 0.1, 29.0, 0.0])
    endpoint = HeliocentricEndpoint(
        "earth",
        SUN_FRAME,
        (0.0, 1000.0),
        lambda t: np.r_[endpoint_state[:3] + t * endpoint_state[3:], endpoint_state[3:]],
        epoch_anchor="JDUTC:2457065.5",
    )
    truth = CartesianEstimate(model.frame(0.0), state, np.diag([1.0e4] * 3 + [1.0e-2] * 3))
    rows = []
    for index, epoch in enumerate((100.0, 250.0, 400.0, 550.0, 700.0)):
        template = HeliocentricObservation("range", epoch, 0.0, 1.0, endpoint)
        value = float(predict_heliocentric_observation(model, truth, template))
        rows.append(
            {
                "kind": "range",
                "epoch_s": epoch,
                "value": value,
                "sigma": 1.0,
                "observer": "earth",
                "light_time": False,
                "partition": "holdout" if index == 4 else "fit",
            }
        )
    source = _write(tmp_path / "heliocentric_observations.json", {"observations": rows})
    settings = {
        "model": {"duration_s": 1000.0, "initial_jd_utc": 2457065.5},
        "initial_state": state.tolist(),
        "prior": {
            "state": (state + np.array([1.0, -1.0, 0.0, 1.0e-4, -1.0e-4, 0.0])).tolist(),
            "covariance": np.diag([1.0e4] * 3 + [1.0e-2] * 3).tolist(),
        },
        "endpoints": {
            "earth": {"state": endpoint_state.tolist(), "coverage_s": [0.0, 1000.0], "epoch_anchor": "JDUTC:2457065.5"}
        },
        "max_nfev": 6,
    }
    return source, settings


def test_heliocentric_forecast_preserves_frame_covariance_and_holdout(tmp_path):
    source, settings = _heliocentric_fixture(tmp_path)
    settings = dict(settings)
    settings["forecast"] = {
        "start_s": 0.0,
        "stop_s": 900.0,
        "coarse_samples": 11,
        "target": {
            "name": "target",
            "state": [150_000_500.0, 0.0, 0.0, 0.0, 29.733, 0.0],
            "coverage_s": [0.0, 1000.0],
            "epoch_anchor": "JDUTC:2457065.5",
        },
    }
    result = run("heliocentric_forecast", settings, {"observations": source}, tmp_path / "heliocentric")
    assert result["model"]["frame"] == SUN_FRAME
    assert result["covariance"]["mathematically_valid"]
    assert result["holdout"]["status"] == "evaluated"
    assert result["forecast"]["evidence_status"] == "evaluated"
    from sim.tests.test_receipt_handoff import check_od_transfer

    check_od_transfer(tmp_path, "heliocentric_forecast", settings, {"observations": source})


def _cislunar_fixture(tmp_path: Path):
    model = CislunarCR3BP(1000.0, adaptive_atol=1.0e-9, adaptive_rtol=1.0e-9)
    truth = np.hstack((cr3bp_halo_seed_state_km_s(family="l1_large"), cr3bp_halo_seed_state_km_s(family="nrho")))
    sensors = (
        CislunarSensor("inter_range", sigma=0.02, name="crosslink"),
        CislunarSensor("inter_range_rate", sigma=2.0e-5, name="doppler"),
    )
    observations = generate_cislunar_observations(model, truth, (0.0, 250.0, 500.0, 750.0), sensors, add_noise=False)
    rows = []
    for index, row in enumerate(observations.observations):
        rows.append(
            {
                "time_s": row.time_s,
                "kind": row.kind,
                "value": row.value.tolist(),
                "sigma": row.sigma.tolist(),
                "source": row.source,
                "target": row.target,
                "station_body": row.station_body,
                "station_latitude_rad": row.station_latitude_rad,
                "station_longitude_rad": row.station_longitude_rad,
                "minimum_elevation_deg": row.minimum_elevation_deg,
                "clocked": False,
                "sensor_name": row.sensor_name,
                "arc_id": row.arc_id,
                "partition": "holdout" if index >= len(observations.observations) - 2 else "fit",
            }
        )
    source = _write(tmp_path / "cislunar_observations.json", {"observations": rows})
    prior = truth.copy()
    prior[:12] += 0.1
    settings = {
        "model": {"duration_s": 1000.0, "adaptive_atol": 1.0e-9, "adaptive_rtol": 1.0e-9},
        "prior": {"state": prior.tolist(), "covariance": np.diag(np.full(12, 2.0**2)).tolist()},
        "estimate_clocks": False,
        "max_nfev": 4,
    }
    return source, settings


def test_cislunar_joint_and_sequential_keep_native_parameter_order_and_holdout(tmp_path):
    source, settings = _cislunar_fixture(tmp_path)
    joint = run("cislunar_joint", settings, {"observations": source}, tmp_path / "cislunar_joint")
    sequential = run("cislunar_sequential", settings, {"observations": source}, tmp_path / "cislunar_sequential")
    assert joint["fit"]["parameter_order"][:3] == ["a.x", "a.y", "a.z"]
    assert joint["model"]["frame"] == "Earth-Moon rotating CR3BP state"
    assert joint["holdout"]["status"] == "evaluated"
    assert sequential["holdout"]["status"] == "evaluated"
    assert sequential["covariance"]["ordering"][:3] == ["x", "y", "z"] or sequential["covariance"]["ordering"][:3] == [
        "a.x",
        "a.y",
        "a.z",
    ]


@pytest.mark.parametrize("estimator", ["ekf", "ukf"])
def test_earth_sequential_sparse_holdout_uses_owner_substeps(tmp_path, estimator):
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.dynamics.orbit.propagator import OrbitPropagator

    prop = OrbitPropagator(integrator="rk4", numeric_backend="python")
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    settings = dict(
        initial_state=state.tolist(), numeric_backend="python", estimator=estimator,
        integration_substep_s=20.0, fit_duration_s=40.0, initial_covariance=(np.eye(6) * 1e-10).tolist(),
    )
    rows = []
    for i in range(93):
        if i:
            state = prop.propagate(state, 20.0, (i - 1) * 20.0, np.zeros(3), {}, ctx)
        if i in (0, 1, 2, 92):
            rows.append(dict(time_s=i * 20.0, position_eci_km=state[:3].tolist(), velocity_eci_km_s=state[3:].tolist()))
    packet = ingest_observations(object_id="probe", observations=rows)
    source = _write(tmp_path / "packet.json", packet.to_dict())
    result = run("earth_sequential", settings, {"observations": source}, tmp_path / "out")
    assert result["holdout"]["count"] == 1
    residual = np.asarray(result["holdout"]["records"][0]["residual"], dtype=float)
    np.testing.assert_allclose(residual[:3], 0.0, atol=2e-6)


def test_earth_sequential_uses_measurement_dimension_and_supplied_sigmas(tmp_path):
    rows = []
    for i in range(4):
        row = dict(time_s=float(i), position_eci_km=[7000.02, 7.5 * i, 0.0])
        sigmas = [0.01, 0.02, 0.03]
        if i == 1:
            row["velocity_eci_km_s"] = [0.0, 7.5, 0.0]
            sigmas += [2e-4] * 3
        rows.append(dict(row, covariance=np.diag(np.square(sigmas)).tolist()))
    packet = ingest_observations(object_id="probe", observations=rows)
    source = _write(tmp_path / "packet.json", packet.to_dict())
    settings = dict(initial_state=[7000., 0., 0., 0., 7.5, 0.], fit_duration_s=2., numeric_backend="python")
    result = run("earth_sequential", settings, {"observations": source}, tmp_path / "out")
    samples = result["fit"]["records"] + result["holdout"]["records"]
    for row, sample in zip(rows, samples, strict=True):
        sigma = np.sqrt(np.diag(row["covariance"]))
        assert sample["kind"] == ("eci_position" if sigma.size == 3 else "eci_position_velocity")
        np.testing.assert_allclose(
            np.asarray(sample["normalized_residual"], dtype=float), np.asarray(sample["residual"], dtype=float) / sigma,
        )


def test_earth_batch_and_sequential_use_their_maintained_owners(tmp_path):
    rows = []
    for epoch in (0.0, 100.0, 200.0, 300.0, 400.0, 500.0):
        rows.append(
            {
                "time_s": epoch,
                "position_eci_km": [7000.0, 0.01 * epoch, 0.0],
                "velocity_eci_km_s": [0.0, 0.01, 0.0],
                "position_sigma_km": 0.1,
                "velocity_sigma_km_s": 1.0e-3,
            }
        )
    packet = ingest_observations(object_id="probe", observations=rows, source_label="receipt-test")
    source = _write(tmp_path / "earth_packet.json", packet.to_dict())
    settings = {
        "fit_duration_s": 300.0,
        "holdout_duration_s": 200.0,
        "dt_s": 100.0,
        "numeric_backend": "python",
        "max_nfev": 2,
        "initial_state_eci_km_s": [7000.0, 0.0, 0.0, 0.0, 0.01, 0.0],
        "initial_covariance": np.diag([1.0] * 3 + [1.0e-4] * 3).tolist(),
    }
    batch = run("earth_batch", settings, {"observations": source}, tmp_path / "earth_batch")
    sequential = run("earth_sequential", settings, {"observations": source}, tmp_path / "earth_sequential")
    assert batch["model"]["frame"] == "ECI"
    assert batch["holdout"]["status"] == "evaluated"
    assert sequential["holdout"]["status"] == "evaluated"
    assert sequential["covariance"]["mathematically_valid"]
    assert (tmp_path / "earth_batch" / "od_extended_result.json").is_file()
    from sim.tests.test_receipt_handoff import check_od_transfer

    check_od_transfer(tmp_path, "earth_batch", settings, {"observations": source})
    joint = dict(settings, estimate="state,srp_scale", srp=True)
    check_od_transfer(tmp_path, "earth_joint", joint, {"observations": source})
    joint_path = tmp_path / "bundle_earth_joint/new/solution/od_extended_result.json"
    assert json.loads(joint_path.read_text())["covariance"]["ordering"][-1] == "srp_scale"
    check_od_transfer(tmp_path, "earth_sequential", settings, {"observations": source})


def test_earth_partition_honors_nested_windows_and_sequential_default_holdout(tmp_path):
    rows = []
    for epoch in (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0):
        rows.append(
            {
                "time_s": epoch,
                "position_eci_km": [7000.0, 0.01 * epoch, 0.0],
                "velocity_eci_km_s": [0.0, 0.01, 0.0],
                "position_sigma_km": 0.1,
                "velocity_sigma_km_s": 1.0e-3,
                "partition": "holdout" if epoch == 400.0 else "unassigned",
            }
        )
    packet = ingest_observations(object_id="probe", observations=rows, source_label="receipt-test")
    source = _write(tmp_path / "earth_packet.json", packet.to_dict())
    settings = {
        "fit": {"duration_s": 300.0},
        "holdout": {"duration_s": 100.0},
        "dt_s": 100.0,
        "numeric_backend": "python",
        "max_nfev": 1,
        "initial_state_eci_km_s": [7000.0, 0.0, 0.0, 0.0, 0.01, 0.0],
        "initial_covariance": np.diag([1.0] * 3 + [1.0e-4] * 3).tolist(),
    }
    fit_indices, holdout_indices, fit_duration, holdout_duration = _earth_partition(
        packet.observations, settings
    )
    assert fit_indices == [0, 1, 2, 3]
    assert holdout_indices == [4]
    assert fit_duration == 300.0
    assert holdout_duration == 100.0

    batch = run("earth_batch", settings, {"observations": source}, tmp_path / "earth_batch_window")
    sequential = run("earth_sequential", settings, {"observations": source}, tmp_path / "earth_sequential_window")
    assert batch["fit"]["count"] == 4
    assert batch["holdout"]["count"] == 1
    assert sequential["fit"]["count"] == 4
    assert sequential["holdout"]["count"] == 1

    omitted = dict(settings)
    omitted.pop("holdout")
    _, default_holdout_indices, _, default_holdout_duration = _earth_partition(
        packet.observations, omitted, holdout_to_end_if_omitted=True
    )
    assert default_holdout_indices == [4, 5, 6]
    assert default_holdout_duration == 300.0


def test_earth_ogp_uses_native_teme_owner_and_mean_element_handoff(tmp_path):
    line1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
    line2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
    elements = parse_tle_lines(line1, line2)
    observations = []
    for minutes in (0.0, 2.0, 4.0, 6.0, 8.0):
        state = sgp4_propagate_teme(elements, minutes)
        observations.append(
            {
                "jd_utc": elements.epoch_jd_utc + minutes / 1440.0,
                "position_teme_km": state.position_teme_km.tolist(),
                "velocity_teme_km_s": state.velocity_teme_km_s.tolist(),
            }
        )
    packet = {
        "schema_version": 1,
        "kind": "oel.ogp_pv_observation_packet",
        "measurement_contract": "oel_ogp_teme_pv_observations_v1",
        "template_tle": {"line1": line1, "line2": line2},
        "observations": observations,
        "fit_options": {
            "fit_until_jd_utc": observations[2]["jd_utc"],
            "max_nfev": 2,
            "propagation_backend": "scalar_reference",
        },
    }
    source = _write(tmp_path / "ogp_packet.json", packet)
    result = run("earth_ogp", {}, {"observations": source}, tmp_path / "ogp")
    assert result["model"]["frame"] == "TEME"
    assert result["holdout"]["status"] == "evaluated"
    assert result["handoff"]["status"] == "emitted"
    from sim.receipts.od_extended import _ogp_product_identity

    issued = json.loads(Path(result["handoff"]["product_path"]).read_text())
    assert issued["product_id"] == result["handoff"]["product_id"]
    issued["payload"]["mean_elements"]["frame"] = "changed"
    assert _ogp_product_identity(issued) != result["handoff"]["product_semantic_sha256"]
    from sim.tests.test_receipt_handoff import check_od_transfer

    check_od_transfer(tmp_path, "earth_ogp", {}, {"observations": source})
    check_od_transfer(tmp_path, "ogp_batch", {}, {"observations": source})
    assert result["covariance"]["ordering"]

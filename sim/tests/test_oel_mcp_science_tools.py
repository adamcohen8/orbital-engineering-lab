from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

from integrations.oel_mcp.policy import MCPPathPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.science_tools import (
    SCIENCE_TOOL_CONTRACTS,
    SCIENCE_TOOL_IDS,
    ScienceMCPHandlers,
)

_ISS_TLE_LINE1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
_ISS_TLE_LINE2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"


class _ScienceHarness(ScienceMCPHandlers):
    def __init__(self, root: Path) -> None:
        self.path_policy = MCPPathPolicy.configured(read_roots=(root,), write_roots=(root,))

    def _envelope(self, *, contract, arguments, operation, evidence=None, outcome_status=None):
        return operation()


def test_science_contracts_are_closed_and_public_local() -> None:
    assert tuple(contract.tool_id for contract in SCIENCE_TOOL_CONTRACTS) == SCIENCE_TOOL_IDS
    assert all(contract.deployment_profiles == ("public_local",) for contract in SCIENCE_TOOL_CONTRACTS)
    assert all(not contract.writes and not contract.executes for contract in SCIENCE_TOOL_CONTRACTS)
    assert all(contract.input_schema["additionalProperties"] is False for contract in SCIENCE_TOOL_CONTRACTS)


def test_observation_treatment_comparison_uses_authorized_paths(tmp_path: Path) -> None:
    left = {
        "schema": "oel.observation_treatment.v1",
        "source": "left",
        "id_namespace": "test",
        "observations": [{"observation_id": "obs-1", "partition": "fit", "uncertainty": {"sigma": 1.0}}],
        "complete_partitions": ["fit"],
    }
    right = {
        **left,
        "source": "right",
        "observations": [{"observation_id": "obs-1", "partition": "holdout", "uncertainty": {"sigma": 2.0}}],
        "complete_partitions": ["holdout"],
    }
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    harness = _ScienceHarness(tmp_path)
    result = harness._compare_observation_treatments(
        SCIENCE_TOOL_CONTRACTS[2], {"left_path": str(left_path), "right_path": str(right_path)}
    )
    comparison = result["comparison"]
    assert comparison["identity_status"] == "matched_by_stable_id"
    assert comparison["partition_changes"] == [{"observation_id": "obs-1", "left": "fit", "right": "holdout"}]
    assert comparison["treatment_comparison"]["uncertainty"]["changed"]


def test_residual_stream_validation_and_mcp_limits(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from integrations.oel_mcp import science_tools

    root = tmp_path / "authorized"
    root.mkdir()
    harness = _ScienceHarness(root)
    manifest = root / "fit.json"
    payload = {"schema": "oel.observation_treatment.v1", "source": "fit", "id_namespace": "test"}

    def compare(*files):
        manifest.write_text(json.dumps({**payload, "residual_csv": files}), encoding="utf-8")
        return harness._compare_observation_treatments(
            SCIENCE_TOOL_CONTRACTS[2], {"left_path": str(manifest), "right_path": str(manifest)}
        )["comparison"]

    header = "observation_id,partition,position_sigma_km"
    fit = root / "fit.csv"
    for content, error in [
        (f"{header},position_sigma_km\na,fit,42,0.05\n", "Duplicate"),
        (f"{header}\na,fit,0.05,42\n", "column count"),
        (f"{header}\na,fit,0.05\nb\n", "column count"),
        (f'{header}\na,fit,"0.05', "Invalid residual CSV"),
        (f"{header}\na,fit,NaN\n", "must be finite"),
    ]:
        fit.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            compare("fit.csv")

    fit.write_text(f"{header}\na,fit,0.05\n", encoding="utf-8")
    (root / "holdout.csv").write_text(f"{header}\nb,holdout,\n", encoding="utf-8")
    monkeypatch.setattr(science_tools, "_MAX_TREATMENT_ROWS", 2)
    report = compare("fit.csv", "holdout.csv")
    assert report["left"]["reported_treatments"] == {"a": {"uncertainty": {"position_sigma_km": 0.05}}, "b": {}}
    with pytest.raises(ValueError, match="limited to 2 rows"):
        compare("fit.csv", "holdout.csv", "fit.csv")
    (tmp_path / "outside.csv").write_text(f"{header}\nc,fit,1\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        compare("../outside.csv")


def test_zero_and_multi_revolution_lambert_are_delegated() -> None:
    harness = _ScienceHarness(Path("/tmp"))
    zero = harness._solve_lambert(
        SCIENCE_TOOL_CONTRACTS[3],
        {
            "r1_km": [7000.0, 0.0, 0.0],
            "r2_km": [0.0, 7000.0, 0.0],
            "time_of_flight_s": 3600.0,
            "mu_km3_s2": 398600.4418,
            "short_way": True,
            "revolutions": 0,
            "max_iterations": 100,
            "tolerance_s": 1.0e-7,
            "backend": "python",
        },
    )
    assert zero["solution"]["branches"][0]["converged"] is True
    multi = harness._solve_lambert(
        SCIENCE_TOOL_CONTRACTS[3],
        {
            "r1_km": [1.0, 0.0, 0.0],
            "r2_km": [0.0, 0.8, 0.6],
            "time_of_flight_s": 2 * 3.141592653589793 + 0.25 * 2 * 3.141592653589793,
            "mu_km3_s2": 1.0,
            "short_way": True,
            "revolutions": 1,
            "tolerance_s": 1.0e-9,
        },
    )
    assert {branch["branch"] for branch in multi["solution"]["branches"]} == {"lower_phase", "higher_phase"}


def test_lambert_uses_the_engine_earth_default_at_the_feasibility_boundary(tmp_path: Path) -> None:
    from sim.dynamics.orbit import solve_lambert_universal_variable, solve_multi_revolution_lambert

    harness = _ScienceHarness(tmp_path)
    contract = SCIENCE_TOOL_CONTRACTS[3]
    endpoints = {"r1_km": [7000.0, 0.0, 0.0], "r2_km": [0.0, 7000.0, 0.0]}
    zero = {**endpoints, "time_of_flight_s": 3600.0}
    branch = harness._solve_lambert(contract, zero)["solution"]["branches"][0]
    assert branch["v1_km_s"] == solve_lambert_universal_variable(**zero).v1_km_s.tolist()

    multi = {**endpoints, "revolutions": 1}
    minimum = solve_multi_revolution_lambert(**multi, time_of_flight_s=1.0).minimum_time_s
    for offset, count in [(-1e-6, 0), (0.0, 1), (1e-6, 2)]:
        args = {**multi, "time_of_flight_s": minimum + offset}
        solution = harness._solve_lambert(contract, args)["solution"]
        assert solution["minimum_time_s"] == minimum
        assert len(solution["branches"]) == count

    # An explicit alternative GM must still move the minimum.
    override = {**multi, "time_of_flight_s": minimum, "mu_km3_s2": 398600.4418}
    explicit = harness._solve_lambert(contract, override)["solution"]
    assert explicit["minimum_time_s"] == solve_multi_revolution_lambert(**override).minimum_time_s
    assert len(explicit["branches"]) == 2


def test_multi_revolution_lambert_respects_explicit_python_backend(tmp_path: Path, monkeypatch) -> None:
    from sim import rust_lambert_backend

    def unexpected_native():
        raise AssertionError("An explicit Python request probed the native Lambert backend")

    monkeypatch.setattr(rust_lambert_backend, "_extension", unexpected_native)
    result = _ScienceHarness(tmp_path)._solve_lambert(
        SCIENCE_TOOL_CONTRACTS[3],
        {
            "r1_km": [1.0, 0.0, 0.0],
            "r2_km": [0.0, 0.8, 0.6],
            "time_of_flight_s": 1.25 * math.tau,
            "mu_km3_s2": 1.0,
            "revolutions": 1,
            "backend": "python",
        },
    )
    assert [branch["branch"] for branch in result["solution"]["branches"]] == ["lower_phase", "higher_phase"]


def test_planetary_config_summary_redacts_resource_paths(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config_path = tmp_path / "mars.yaml"
    config = (root / "configs/mars_reference_drag.yaml").read_text(encoding="utf-8")
    config = config.replace("output_dir: outputs/mars_reference_drag", f"output_dir: {tmp_path / 'outputs'}")
    config_path.write_text(config, encoding="utf-8")
    harness = _ScienceHarness(tmp_path)
    summary = harness._inspect_planetary_config(
        SCIENCE_TOOL_CONTRACTS[4], {"config_path": str(config_path)}
    )
    assert summary["status"] == "completed"
    assert summary["config"]["central_body"] == "mars"
    atmosphere = summary["config"]["planetary"]["atmosphere"]
    assert atmosphere["model"] == "mars_reference_table"
    assert "data_path" not in atmosphere
    assert summary["config"]["force_sampling_frames"] == ["J2000", "RTN"]
    assert summary["config"]["frame_ids"] == {
        "gravity_frame": "IAU1991_MARS",
        "atmosphere_frame": "IAU2000_MARS",
    }


def test_planetary_apsis_budget_accounts_for_checkpoint_replays(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import yaml

    from sim.dynamics.planetary import runtime
    from sim.tests.test_planetary_attitude import rotating

    class RuntimeRequested(Exception):
        pass

    def stop_before_propagation(*args):
        raise RuntimeRequested

    monkeypatch.setattr(runtime, "create_runtime", stop_before_propagation)
    harness = _ScienceHarness(tmp_path)
    config_path = tmp_path / "probe.yaml"

    def request(raw, tolerance=1e-6):
        raw["outputs"]["output_dir"] = str(tmp_path / "outputs")
        config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return harness._sample_planetary_apsis(
            SCIENCE_TOOL_CONTRACTS[5],
            {"config_path": str(config_path), "object_id": "probe", "kind": "apoapse",
             "bracket_s": [119.0, 120.0], "time_tolerance_s": tolerance},
        )

    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "configs/mars_reference_drag.yaml").read_text(encoding="utf-8"))
    orbit = raw["simulator"]["dynamics"]["orbit"]
    orbit["orbit_substep_s"] = 0.001
    # The two endpoints alone cost 239,000 substeps from the initial state.
    with pytest.raises(ValueError, match="bounded sampling budget"):
        request(raw)
    orbit["orbit_substep_s"] = 0.0025
    # Even with no bisection, the final trial takes the cost over 100,000.
    with pytest.raises(ValueError, match="bounded sampling budget"):
        request(raw, tolerance=1.0)
    orbit["orbit_substep_s"] = 0.004
    with pytest.raises(RuntimeRequested):
        request(raw, tolerance=1.0)
    orbit["orbit_substep_s"] = "0.05"  # Numeric strings are accepted by the loader.
    with pytest.raises(RuntimeRequested):
        request(raw)
    with pytest.raises(ValueError, match="bisection iteration budget"):
        request(raw, tolerance=5e-324)

    raw = rotating(duration=120.0)
    attitude = raw["simulator"]["dynamics"]["attitude"]
    attitude["attitude_substep_s"] = 0.05
    with pytest.raises(RuntimeRequested):
        request(raw)
    # Disturbance torques add two orbit propagations per attitude step.
    attitude["disturbance_torques"] = {"gravity_gradient": True}
    with pytest.raises(ValueError, match="bounded sampling budget"):
        request(raw)


def test_planetary_apsis_sampling_delegates_to_native_runtime(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = (root / "configs/mars_reference_drag.yaml").read_text(encoding="utf-8")
    config = config.replace("duration_s: 120.0", "duration_s: 12000.0")
    config = config.replace("ecc: 0.0", "ecc: 0.02")
    config = config.replace("enabled: true", "enabled: false", 1)
    config = config.replace("model: mars_reference_table", "model: none")
    config = config.replace("output_dir: outputs/mars_reference_drag", f"output_dir: {tmp_path / 'outputs'}")
    config_path = tmp_path / "mars_apsis.yaml"
    config_path.write_text(config, encoding="utf-8")
    harness = _ScienceHarness(tmp_path)
    result = harness._sample_planetary_apsis(
        SCIENCE_TOOL_CONTRACTS[5],
        {
            "config_path": str(config_path),
            "object_id": "probe",
            "bracket_s": [2_000.0, 4_000.0],
            "kind": "apoapse",
            "nominal_time_s": 3_200.0,
            "time_tolerance_s": 1.0e-5,
            "radial_noise_floor_km_s": 1.0e-12,
        },
    )
    assert result["status"] == "completed"
    assert result["event_found"] is True
    assert result["sample"]["kind"] == "apoapse"
    assert result["sample"]["frame"] == "J2000"


def test_sgp4_observation_sampling_delegates_to_public_owner() -> None:
    harness = _ScienceHarness(Path("/tmp"))
    result = harness._sample_sgp4_observation_treatments(
        SCIENCE_TOOL_CONTRACTS[6],
        {
            "object_id": "iss",
            "line1": _ISS_TLE_LINE1,
            "line2": _ISS_TLE_LINE2,
            "duration_s": 600.0,
            "dt_s": 120.0,
            "start_jd_utc": 2460310.5,
            "position_sigma_km": 1.0,
            "velocity_sigma_km_s": 1.0e-3,
            "frame_transform": "teme_to_eci_iau80",
        },
    )
    assert result["status"] == "completed"
    assert result["sample_count"] == 6
    assert result["packet"]["kind"] == "oel.observation_packet"
    assert result["packet"]["source"]["type"] == "sgp4_tle_sample"
    assert result["summary"]["has_velocity"] is True
    assert any("catalog-ephemeris screening inputs" in warning for warning in result["packet"]["warnings"])
    packet = result["packet"]
    assert packet["frame"] == "ECI"
    assert packet["normalized_units"] == {"position": "km", "velocity": "km/s", "time": "s"}
    assert packet["observation_contract"]["time_system"] == "utc_julian_date"
    assert packet["observation_contract"]["frame"] == "ECI"
    assert packet["observation_contract"]["source_frame"] == "ECI"
    assert packet["source"]["metadata"]["propagation"]["state_history_frame"] == "eci"
    assert packet["source"]["metadata"]["propagation"]["frame_transform"] == "teme_to_eci_iau80"
    for index, row in enumerate(packet["observations"]):
        assert row["frame"] == "ECI"
        assert row["time_system"] == "utc_julian_date"
        assert row["time_s"] == index * 120.0
        assert math.isclose(
            row["jd_utc"],
            2460310.5 + row["time_s"] / 86_400.0,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )

    # The returned packet remains consumable by OEL's public normalization
    # and inspection APIs after JSON transport.
    from sim import inspect_observation_packet, observation_packet_from_dict

    round_tripped = observation_packet_from_dict(json.loads(json.dumps(packet)))
    inspected = inspect_observation_packet(round_tripped)
    assert inspected["observation_count"] == result["sample_count"]
    assert inspected["frame"] == "ECI"


def test_sgp4_observation_sampling_enforces_sample_budget() -> None:
    harness = _ScienceHarness(Path("/tmp"))
    for dt_s in (1.0, 1.0e-320):
        try:
            harness._sample_sgp4_observation_treatments(
                SCIENCE_TOOL_CONTRACTS[6],
                {
                    "object_id": "iss",
                    "line1": _ISS_TLE_LINE1,
                    "line2": _ISS_TLE_LINE2,
                    "duration_s": 600.0,
                    "dt_s": dt_s,
                },
            )
        except ValueError as exc:
            assert "sample limit" in str(exc)
        else:
            raise AssertionError("unbounded SGP4 observation sampling was accepted")


def test_sgp4_observation_sampling_result_stays_under_mcp_budget(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    handler = PublicOELMCPHandlers(
        profile="public_local",
        read_roots=(root, tmp_path),
        write_roots=(root / "outputs", tmp_path),
    )
    response = handler.call(
        "oel.sample_sgp4_observation_treatments.v1",
        {
            "object_id": "x" * 160,
            "line1": _ISS_TLE_LINE1,
            "line2": _ISS_TLE_LINE2,
            "duration_s": 511.0,
            "dt_s": 1.0,
            "source_label": "x" * 200,
            "position_sigma_km": 1.0e6,
            "velocity_sigma_km_s": 1.0e6,
            "handling": {"marking": "public", "release_scope": "public"},
        },
    )
    assert response["status"] == "completed"
    assert response["result"]["sample_count"] == 512
    result_bytes = len(json.dumps(response["result"], separators=(",", ":")).encode("utf-8"))
    assert result_bytes < 1_000_000


def test_public_handler_returns_valid_envelopes_for_all_science_tools(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    handler = PublicOELMCPHandlers(
        profile="public_local",
        read_roots=(root, tmp_path),
        write_roots=(root / "outputs", tmp_path),
    )
    handling = {"marking": "public", "release_scope": "public"}
    catalog = handler.call("oel.inspect_planetary_models.v1", {"handling": handling})
    assert catalog["status"] == "completed"
    assert catalog["result"]["catalog"]["schema"] == "oel.planetary_model_catalog.v1"

    sample = handler.call(
        "oel.sample_planetary_forces.v1",
        {
            "config_path": str(root / "configs/mars_reference_drag.yaml"),
            "object_id": "probe",
            "frame": "J2000",
            "t_s": 0.0,
            "handling": handling,
        },
    )
    assert sample["status"] == "completed"
    assert sample["result"]["sample"]["object_id"] == "probe"

    left = {
        "schema": "oel.observation_treatment.v1",
        "source": "left",
        "id_namespace": "e2e",
        "observations": [{"observation_id": "obs-1", "partition": "fit"}],
        "complete_partitions": ["fit"],
    }
    right = {**left, "source": "right"}
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    comparison = handler.call(
        "oel.compare_observation_treatments.v1",
        {"left_path": str(left_path), "right_path": str(right_path), "handling": handling},
    )
    assert comparison["status"] == "completed"
    assert comparison["result"]["comparison"]["identity_status"] == "matched_by_stable_id"

    lambert = handler.call(
        "oel.solve_lambert.v1",
        {
            "r1_km": [7000.0, 0.0, 0.0],
            "r2_km": [0.0, 7000.0, 0.0],
            "time_of_flight_s": 3600.0,
            "mu_km3_s2": 398600.4418,
            "short_way": True,
            "revolutions": 0,
            "max_iterations": 100,
            "tolerance_s": 1.0e-7,
            "backend": "python",
            "handling": handling,
        },
    )
    assert lambert["status"] == "completed"
    assert lambert["result"]["solution"]["branches"][0]["converged"] is True

    config_summary = handler.call(
        "oel.inspect_planetary_config.v1",
        {"config_path": str(root / "configs/mars_reference_drag.yaml"), "handling": handling},
    )
    assert config_summary["status"] == "completed"
    assert config_summary["result"]["config"]["central_body"] == "mars"

    apsis_config = (root / "configs/mars_reference_drag.yaml").read_text(encoding="utf-8")
    apsis_config = apsis_config.replace("duration_s: 120.0", "duration_s: 12000.0")
    apsis_config = apsis_config.replace("ecc: 0.0", "ecc: 0.02")
    apsis_config = apsis_config.replace("enabled: true", "enabled: false", 1)
    apsis_config = apsis_config.replace("model: mars_reference_table", "model: none")
    apsis_config = apsis_config.replace("output_dir: outputs/mars_reference_drag", f"output_dir: {tmp_path / 'apsis-outputs'}")
    apsis_path = tmp_path / "mars_apsis.yaml"
    apsis_path.write_text(apsis_config, encoding="utf-8")
    apsis = handler.call(
        "oel.sample_planetary_apsis.v1",
        {
            "config_path": str(apsis_path),
            "object_id": "probe",
            "bracket_s": [2_000.0, 4_000.0],
            "kind": "apoapse",
            "nominal_time_s": 3_200.0,
            "time_tolerance_s": 1.0e-5,
            "radial_noise_floor_km_s": 1.0e-12,
            "handling": handling,
        },
    )
    assert apsis["status"] == "completed"
    assert apsis["result"]["event_found"] is True

    sgp4 = handler.call(
        "oel.sample_sgp4_observation_treatments.v1",
        {
            "object_id": "iss",
            "line1": _ISS_TLE_LINE1,
            "line2": _ISS_TLE_LINE2,
            "duration_s": 600.0,
            "dt_s": 120.0,
            "position_sigma_km": 1.0,
            "velocity_sigma_km_s": 1.0e-3,
            "frame_transform": "teme_to_eci_iau80",
            "handling": handling,
        },
    )
    assert sgp4["status"] == "completed"
    assert sgp4["result"]["sample_count"] == 6
    assert sgp4["result"]["packet"]["object_id"] == "iss"


def test_custom_planetary_resource_is_consumed_from_authorized_snapshot(
    tmp_path: Path, monkeypatch
) -> None:
    """A resource cannot be reopened at its caller-controlled pathname."""

    root = Path(__file__).resolve().parents[2]
    bundled = root / "sim/dynamics/planetary/data/mars_reference_atmosphere.json"
    custom = tmp_path / "custom_atmosphere.json"
    shutil.copyfile(bundled, custom)
    digest = hashlib.sha256(custom.read_bytes()).hexdigest()
    config = (root / "configs/mars_reference_drag.yaml").read_text(encoding="utf-8")
    config = config.replace(
        "model: mars_reference_table",
        f"model: table\n      data_path: {custom.name}\n      sha256: {digest}",
    )
    config = config.replace("output_dir: outputs/mars_reference_drag", f"output_dir: {tmp_path / 'outputs'}")
    config_path = tmp_path / "custom_mars.yaml"
    config_path.write_text(config, encoding="utf-8")

    from sim.dynamics.planetary import resources

    real_read = resources.ResourceReceipt.read
    custom_path = custom.resolve()

    def guarded_read(cls, path, expected_sha256=None, *, max_bytes=resources.MAX_RESOURCE_BYTES):
        if Path(path).resolve() == custom_path:
            raise AssertionError("runtime reopened the original custom resource")
        return real_read(path, expected_sha256, max_bytes=max_bytes)

    monkeypatch.setattr(resources.ResourceReceipt, "read", classmethod(guarded_read))
    handler = _ScienceHarness(tmp_path)
    response = handler._sample_planetary_forces(
        SCIENCE_TOOL_CONTRACTS[1],
        {
            "config_path": str(config_path),
            "object_id": "probe",
            "frame": "J2000",
            "t_s": 0.0,
        },
    )
    assert response["status"] == "completed"
    assert response["sample"]["central_body"] == "mars"


def test_planetary_object_selection_lists_only_bounded_enabled_identifiers():
    from types import SimpleNamespace

    import pytest

    from sim.dynamics.planetary.sampling import enabled_planetary_object

    active = SimpleNamespace(enabled=True)
    config = SimpleNamespace(objects={"inactive": SimpleNamespace(enabled=False),
                                      **{f"unit-{i}": active for i in range(10)}})
    assert enabled_planetary_object(config, "unit-9") is active
    with pytest.raises(ValueError) as error:
        enabled_planetary_object(config, "unknown")
    message = str(error.value)
    assert "'unit-0'" in message and "'unit-7'" in message
    assert "inactive" not in message and "unit-8" not in message
    assert "…" in message

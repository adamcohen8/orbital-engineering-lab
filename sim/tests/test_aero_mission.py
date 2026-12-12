"""End-to-end checks against the ONP mission adapter."""

import math

import numpy as np
import pytest

from sim.aero.tables import CoefficientTable, research_table
from sim.analysis.aero_mission import initial_state, reference, run_case, validate_case
from sim.analysis.vehicle_definition import default_vehicle_definition
from sim.flight_software.entry_control import solve_trim
from sim.utils.quaternion import dcm_to_quaternion_bn


@pytest.mark.parametrize(
    "bad",
    [
        {"entry_dv_m_s": float("nan")},
        {"passes": 0},
        {"passes": True},
        {"step_scale": 0},
        {"target_deg": -1},
        {"mode": "magic"},
        {"mass_kg": 211, "reserve_kg": 24},
        {"unknown": 1},
    ],
)
def test_bound_inputs(bad):
    with pytest.raises(ValueError):
        validate_case(bad)


def test_trim_and_authority():
    table = CoefficientTable.from_spec(research_table())
    s = initial_state(211.0)
    s.attitude_quat_bn = dcm_to_quaternion_bn(
        reference(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 40.0, 90.0)
    )
    loads = table.evaluate(s, {"density_kg_m3": 1e-6, "drag_earth_rotation_rad_s": 0.0})
    trim = solve_trim(loads, math.radians(25))
    assert trim.attainable
    assert np.linalg.norm(trim.residual_nm) < 1e-7
    assert not solve_trim(loads, 0.001).attainable


def test_unpowered_revolution_and_accounting():
    result = run_case({"mode": "direct", "target_deg": 0.34, "thermal": False})
    summary = result["summary"]
    assert summary["feasible"] and summary["verified_revolutions"] >= 1
    assert summary["plane_change_deg"] == pytest.approx(0.34, abs=0.01)
    assert summary["fuel_kg"] + summary["remaining_kg"] == pytest.approx(24.0)
    assert summary["rcs_kg"] > 0
    assert summary["delta_v_m_s"] == pytest.approx(sum(result["burns"].values()))
    for a, b in zip(result["samples"], result["samples"][1:]):
        assert a["time_s"] + a["dt_s"] == pytest.approx(b["time_s"])
        assert np.linalg.norm(a["attitude_quat_bn"]) == pytest.approx(1.0)
        if a["phase"] == "verify":
            assert not np.any(a["force_eci_n"])


def test_recovered_shortfall_and_no_exit_are_distinct():
    recovered = run_case({"fidelity": "screen"})["summary"]
    assert recovered["status"] == "completed"
    assert recovered["violations"] == "plane"
    assert 0.25 < recovered["plane_change_deg"] < 0.45
    assert 200 < recovered["recovery_dv_m_s"] < 280
    lost = run_case({"fidelity": "screen", "hold_bank": True})["summary"]
    assert lost["status"] == "lost_altitude"
    assert not lost["feasible"] and lost["pass_count"] == 0
    assert lost["plane_change_deg"] > recovered["plane_change_deg"]


def test_direct_budget_shortfall():
    x = run_case({"mode": "direct", "fidelity": "screen"})["summary"]
    assert x["status"] == "fuel_exhausted" and not x["feasible"]
    assert 0 <= x["remaining_kg"] < 0.2


def test_distributed_heat_closes_per_interval():
    result = run_case({})
    assert result["summary"]["verified_revolutions"] > 1
    assert result["summary"]["violations"] == "plane"
    assert result["summary"]["max_sideslip_deg"] < 1.0
    rows = result["samples"]
    for row in rows:
        assert sum(row["heat_energy_j"].values()) == pytest.approx(row["absorbed_energy_j"], abs=1e-6, rel=1e-10)
    energy = rows[-1]["heat_energy_j"]
    assert energy["windward"] > energy["leeward"]
    assert energy["right_leading_edge"] > 0
    assert 500 < result["summary"]["peak_temp_k"] < 1100
    assert result["summary"]["peak_temp_node_id"]
    assert result["summary"]["peak_temp_time_s"] >= 0.0
    assert result["summary"]["peak_temp_time_s"] <= result["summary"]["duration_s"]


def test_explicit_default_vehicle_matches_legacy_case() -> None:
    vehicle = default_vehicle_definition().to_mapping()
    implicit = run_case({"fidelity": "screen", "target_deg": 0.34, "mode": "direct", "thermal": False})
    explicit = run_case({"vehicle": vehicle, "fidelity": "screen", "target_deg": 0.34, "mode": "direct", "thermal": False})
    for key in ("plane_change_deg", "fuel_kg", "remaining_kg", "delta_v_m_s", "duration_s"):
        assert explicit["summary"][key] == pytest.approx(implicit["summary"][key], rel=0.0, abs=1.0e-12)
    assert explicit["summary"]["status"] == implicit["summary"]["status"]
    digest = default_vehicle_definition().content_sha256
    assert explicit["vehicle_definition_sha256"] == digest
    assert explicit["summary"]["vehicle_definition_sha256"] == digest


def test_entry_case_rejects_ambiguous_vehicle_fields() -> None:
    with pytest.raises(ValueError, match="Ambiguous vehicle override"):
        validate_case({"vehicle": default_vehicle_definition().to_mapping(), "aero": {}})


def test_custom_vehicle_properties_are_used_by_atmospheric_adapter() -> None:
    vehicle = default_vehicle_definition().to_mapping()
    vehicle["vehicle_id"] = "low-thrust-study-vehicle"
    vehicle["dry_mass_kg"] = 180.0
    vehicle["components"][0]["mass_kg"] = 180.0
    vehicle["propulsion"]["main_thrust_n"] = 700.0
    vehicle["aero"]["nose_radius_m"] = 0.6
    normalized = validate_case({"vehicle": vehicle, "mass_kg": 211.0, "fidelity": "screen", "thermal": False})
    assert normalized["vehicle"]["vehicle_id"] == "low-thrust-study-vehicle"
    assert normalized["vehicle"]["dry_mass_kg"] == 180.0
    result = run_case({"vehicle": vehicle, "mass_kg": 211.0, "fidelity": "screen", "thermal": False, "target_deg": 0.34, "mode": "direct"})
    assert result["summary"]["remaining_kg"] > 0.0

"""End-to-end Earth--Sun--Mars continuity controls."""

import numpy as np

from sim.estimation.earth_mars_transfer import (
    PHASE_NAMES,
    build_transfer_fixture,
    compare_transfer_runs,
    run_earth_mars_transfer,
)


def test_short_transfer_uses_all_native_origins_and_holds_out_final_row():
    result = run_earth_mars_transfer(build_transfer_fixture())
    assert tuple(row.name for row in result.phases) == PHASE_NAMES
    assert tuple(row.origin for row in result.phases) == (
        "NAIF:399",
        "NAIF:399",
        "NAIF:10",
        "NAIF:10",
        "NAIF:499",
        "NAIF:499",
    )
    assert len(result.spec.phase_intervals) == 6
    controls = result.validation["controls"]
    assert controls["omitted_maneuver"]["status"] == "detected"
    assert controls["lost_covariance_block"]["status"] == "detected"
    assert controls["unavailable_observation"]["position_change_m"] > 0
    assert result.validation["handoff_verified"]
    assert result.validation["withheld_final_observation"]["status"] == "scored_without_assimilation"
    assert result.phases[-1].observation_count == 2
    assert result.events[-1]["type"] == "contact_loss"
    assert result.events[-2]["stm_used"]
    assert result.validation["controls"]["wrong_center"]["status"] == "detected"
    assert result.validation["controls"]["poorly_timed_switch"]["status"] == "detected"


def test_checkpoint_restart_and_late_revision_are_real_modes():
    spec = build_transfer_fixture()
    issued = run_earth_mars_transfer(spec, mode="uninterrupted")
    checkpointed = run_earth_mars_transfer(spec, mode="checkpointed")
    revised = run_earth_mars_transfer(spec, mode="revised")
    assert any(event.get("restart_reconstructed") for event in checkpointed.events)
    late = next(event for event in revised.events if event["type"] == "late_data_revision")
    assert late["assimilated"] and late["as_issued_preserved"]
    comparison = compare_transfer_runs(issued, revised)
    assert comparison["as_issued_forecasts_preserved"]
    assert np.linalg.norm(comparison["state_delta_km_km_s"][:3]) > 0.0


def test_long_fixture_is_explicitly_bounded_consistency_pilot():
    spec = build_transfer_fixture(full_duration=True)
    assert spec.duration_s == 30.0 * 86400.0
    assert spec.boundaries_s[-1] == spec.duration_s
    assert spec.start_utc.startswith("2026-")

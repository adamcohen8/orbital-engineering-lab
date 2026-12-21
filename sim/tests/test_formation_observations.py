from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.estimation.formation_observations import (
    NATIVE_RELATIVE_SCHEMA,
    make_native_relative_arc,
    native_components,
    native_units,
    solve_native_relative_od,
)
from sim.estimation.relative_od import sample_relative_od_observations


def _case(model: str = "relative_range_rate"):
    radius = 7000.0
    mean_motion = float(np.sqrt(EARTH_MU_KM3_S2 / radius**3))
    initial = np.array([0.35, -1.2, 0.25, 2.0e-4, -1.0e-4, 1.5e-4])
    times = np.arange(0.0, 721.0, 60.0)
    noise = {
        "relative_state": np.array([1e-6] * 3 + [1e-10] * 3),
        "relative_range": np.array([1e-6]),
        "relative_range_rate": np.array([1e-6, 1e-10]),
        "relative_angles": np.array([1e-12, 1e-12]),
        "relative_angles_range": np.array([1e-12, 1e-12, 1e-6]),
        "relative_angles_range_rate": np.array([1e-12, 1e-12, 1e-6, 1e-10]),
    }[model]
    arc = sample_relative_od_observations(
        dynamics_model="hcw",
        initial_relative_state_ric=initial,
        times_s=times,
        measurement_model=model,
        noise_diag=noise,
        mean_motion_rad_s=mean_motion,
        numeric_backend="python",
    )
    rows = [
        {
            "measurement_id": f"r-{index:02d}",
            "time_s": observation.time_s,
            "available_s": observation.time_s + 1.0,
            "values": observation.vector.tolist(),
            "covariance": np.diag(noise).tolist(),
            "units": list(native_units(model)),
        }
        for index, observation in enumerate(arc.observations)
    ]
    return rows, initial, mean_motion


def test_native_arc_preserves_identity_mask_units_and_covariance() -> None:
    rows, _initial, _mean_motion = _case("relative_angles_range_rate")
    native = make_native_relative_arc(
        rows,
        chief_id="chief-1",
        deputy_id="deputy-1",
        measurement_model="relative_angles_range_rate",
        issue_cutoff_s=1000.0,
    )
    assert native.to_dict()["schema"] == NATIVE_RELATIVE_SCHEMA
    assert native.observation_ids == tuple(row["measurement_id"] for row in rows)
    assert native_components(native.measurement_model) == (
        "azimuth_rad",
        "elevation_rad",
        "range_km",
        "range_rate_km_s",
    )
    assert native.arc.observations[0].covariance is not None
    np.testing.assert_allclose(native.arc.observations[0].covariance, np.diag([1e-12, 1e-12, 1e-6, 1e-10]))


@pytest.mark.parametrize("model", ["relative_state", "relative_range_rate", "relative_angles_range"])
def test_native_fit_delegates_to_relative_od_with_native_mask(model: str) -> None:
    rows, initial, mean_motion = _case(model)
    result = solve_native_relative_od(
        rows,
        chief_id="chief-1",
        deputy_id="deputy-1",
        measurement_model=model,
        issue_cutoff_s=1000.0,
        dynamics_model="hcw",
        initial_guess_ric=initial + np.array([0.02, -0.02, 0.01, 1e-5, -1e-5, 1e-5]),
        truth_initial_relative_state_ric=initial,
        mean_motion_rad_s=mean_motion,
        fit_duration_s=480.0,
        holdout_duration_s=240.0,
        max_nfev=30,
        numeric_backend="python",
    )
    assert result["native_observation_schema"] == NATIVE_RELATIVE_SCHEMA
    assert result["native_measurement_model"] == model
    assert result["chief_id"] == "chief-1"
    assert result["deputy_id"] == "deputy-1"
    assert result["observation_count"] == len(rows)
    assert result["fit_observation_count"] > result["holdout_observation_count"]
    assert np.isfinite(result["fit_metrics"]["weighted_rms"])


def test_native_arc_rejects_mixed_masks_and_identity_or_unit_mismatch() -> None:
    rows, _initial, _mean_motion = _case("relative_range")
    with pytest.raises(ValueError, match="mixed native measurement masks"):
        altered = [dict(rows[0], measurement_model="relative_state", values=[0.0] * 6, units=["km"] * 3 + ["km/s"] * 3)] + rows[1:]
        make_native_relative_arc(
            altered,
            chief_id="chief-1",
            deputy_id="deputy-1",
            measurement_model="relative_range",
        )
    with pytest.raises(ValueError, match="units"):
        make_native_relative_arc(
            [dict(rows[0], units=["m"])]+rows[1:],
            chief_id="chief-1",
            deputy_id="deputy-1",
            measurement_model="relative_range",
        )
    with pytest.raises(ValueError, match="chief/deputy"):
        make_native_relative_arc(
            [dict(rows[0], chief_id="deputy-1")]+rows[1:],
            chief_id="chief-1",
            deputy_id="deputy-1",
            measurement_model="relative_range",
        )


def test_native_arc_rejects_unavailable_rows_and_non_positive_covariance() -> None:
    rows, _initial, _mean_motion = _case("relative_range")
    with pytest.raises(ValueError, match="unavailable"):
        make_native_relative_arc(
            rows,
            chief_id="chief-1",
            deputy_id="deputy-1",
            measurement_model="relative_range",
            issue_cutoff_s=5.0,
        )
    bad = [dict(rows[0], covariance=[[0.0]])] + rows[1:]
    with pytest.raises(ValueError, match="positive definite"):
        make_native_relative_arc(
            bad,
            chief_id="chief-1",
            deputy_id="deputy-1",
            measurement_model="relative_range",
        )


def _native_replay():
    rows, initial, n = _case("relative_angles_range_rate")
    for row in rows:
        row["time_s"] += 200.0
        row["available_s"] += 200.0
    arc = make_native_relative_arc(
        rows, chief_id="A", deputy_id="B", measurement_model="relative_angles_range_rate",
        measurement_origin="deputy", issue_cutoff_s=930.0,
    )
    kwargs = dict(
        dynamics_model="hcw", initial_guess_ric=-initial, mean_motion_rad_s=n,
        fit_duration_s=480.0, holdout_duration_s=240.0, numeric_backend="python",
    )
    return arc, kwargs


@pytest.mark.parametrize("packed", [True, False])
def test_replay_preserves_measurement_geometry_and_strictest_cutoff(packed):
    arc, kwargs = _native_replay()
    source = arc.to_dict() if packed else arc
    result = solve_native_relative_od(source, issue_cutoff_s=999, **kwargs)
    assert result["measurement_origin"] == "deputy"
    assert result["availability_cutoff_s"] == 930
    assert result["chief_id"] == "A" and result["deputy_id"] == "B"
    assert result["fit_metrics"]["weighted_rms"] < 1e-6
    with pytest.raises(ValueError, match="unavailable"):
        solve_native_relative_od(source, issue_cutoff_s=920, **kwargs)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("override", [
    {"chief_id": "C"}, {"deputy_id": "C"}, {"measurement_model": "relative_range"},
    {"measurement_origin": "chief"}, {"frame": "ECI"}, {"issue_cutoff_s": 700.0},
])
def test_replay_rejects_conflicting_declarations(packed, override):
    arc, kwargs = _native_replay()
    with pytest.raises(ValueError):
        solve_native_relative_od(arc.to_dict() if packed else arc, **kwargs, **override)


def test_native_fit_ledger_cannot_disagree_with_prepared_observations():
    arc, kwargs = _native_replay()
    arc.arc.observations[1].vector[0] += 0.1
    with pytest.raises(ValueError, match="prepared"):
        solve_native_relative_od(arc, **kwargs)


@pytest.mark.parametrize("fault", ["availability", "asymmetric", "origin", "schema", "reserved", "late"])
def test_native_ledger_rejects_invalid_or_reserved_evidence(fault):
    arc, kwargs = _native_replay()
    packet = arc.to_dict()
    row = packet["observations"][2]
    if fault == "availability":
        del row["available_s"]
    elif fault == "asymmetric":
        row["covariance"][0][1] = 0.5e-12
    elif fault == "origin":
        row["measurement_origin"] = "chief"
    elif fault == "schema":
        packet["schema"] = "unknown"
    elif fault == "reserved":
        row["partition"] = "holdout"
    else:
        row["available_s"] = 690
        kwargs["fit_cutoff_s"] = 681
    with pytest.raises(ValueError):
        solve_native_relative_od(packet, **kwargs)


def test_native_fit_cutoff_uses_absolute_availability_and_keeps_future_rows_out_of_fit():
    arc, kwargs = _native_replay()
    kwargs["fit_cutoff_s"] = 681
    result = solve_native_relative_od(arc, **kwargs)
    assert result["fit_cutoff_s"] == 681
    assert result["fit_observation_ids"] == list(arc.observation_ids[:9])
    assert result["holdout_observation_ids"] == list(arc.observation_ids[9:])
    changed = arc.to_dict()
    changed["observations"][-1]["values"][2] += 1.0
    replay = solve_native_relative_od(changed, **kwargs)
    assert result["estimated_initial_state_ric"] == replay["estimated_initial_state_ric"]
    assert result["holdout_metrics"] != replay["holdout_metrics"]
    for invalid in (680, 740):
        with pytest.raises(ValueError, match="fit_cutoff_s"):
            solve_native_relative_od(arc, **dict(kwargs, fit_cutoff_s=invalid))

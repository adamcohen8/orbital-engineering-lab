"""Controls for the frozen cislunar ONP/CR3BP model comparison."""

from dataclasses import replace

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import EARTH_MOON_CR3BP
from sim.estimation.cislunar_model_comparison import (
    CislunarEphemeris,
    CislunarEphemerisONP,
    FrozenCircularAlignment,
    absolute_tracking_observation_set,
    cislunar_ephemeris_fit_model,
    fit_shared_crosslink_forecast,
    generate_absolute_tracking_observations,
    generate_crosslink_observations,
    run_cislunar_model_matrix,
)
from sim.estimation.cislunar_od import CislunarCR3BP


def _fixture():
    epochs = np.arange(0.0, 2401.0, 600.0)
    ephemeris = CislunarEphemeris.synthetic(epochs)
    first = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    second = np.array([7200.0, 0.0, 0.0, 0.0, 7.4, 0.0])
    return epochs, ephemeris, (first, second)


def test_ephemeris_lookup_matches_full_columns_and_owns_results():
    times = np.array([-12.25, 0.0, 0.1, 3.0, 12.875, 101.0])
    rng = np.random.default_rng(9710)
    moon, sun = rng.normal(size=(2, len(times), 6))
    moon[:, 0] = -0.0
    sun[::2, 4] = -0.0
    ephemeris = CislunarEphemeris(times, moon, sun)
    queries = np.concatenate((
        times, (times[1:] + times[:-1]) / 2.0,
        np.nextafter(times[:-1], np.inf), np.nextafter(times[1:], -np.inf),
    ))
    for t in queries:
        result = ephemeris.state_at(t)
        for actual, source in zip(result, (moon, sun), strict=True):
            expected = np.array([np.interp(t, times, source[:, i]) for i in range(6)])
            assert actual.dtype == expected.dtype and actual.shape == (6,)
            assert actual.tobytes() == expected.tobytes()
            assert actual.flags.owndata and actual.flags.writeable
            actual.fill(42.0)
    assert ephemeris.moon_states_km_s.tobytes() == moon.tobytes()
    assert ephemeris.sun_states_km_s.tobytes() == sun.tobytes()
    for t in (np.nextafter(times[0], -np.inf), np.nextafter(times[-1], np.inf)):
        with pytest.raises(ValueError, match="outside"):
            ephemeris.state_at(t)
    with pytest.raises(ValueError, match="time_s must be finite"):
        ephemeris.state_at(np.nan)


def test_frozen_alignment_round_trip_does_not_realign_future_epochs():
    epochs, ephemeris, _states = _fixture()
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    state = np.array([200000.0, -50000.0, 2000.0, 0.2, 0.7, -0.03])
    rotating = alignment.to_rotating(state, float(epochs[-1]))
    recovered = alignment.from_rotating(rotating, float(epochs[-1]))
    np.testing.assert_allclose(recovered, state, rtol=0.0, atol=1e-9)
    # The basis is an epoch-frozen object, not a future Moon direction.
    assert not np.allclose(alignment._rotation(float(epochs[0])), alignment._rotation(float(epochs[-1])))
    assert np.allclose(alignment.basis_eci_from_rotating.T @ alignment.basis_eci_from_rotating, np.eye(3), atol=1e-12)


def test_physical_path_is_the_existing_onp_with_time_dependent_third_body():
    epochs, ephemeris, states = _fixture()
    physical = CislunarEphemerisONP(ephemeris, float(epochs[-1]), integrator="rk4", numeric_backend="python")
    propagated = physical.propagate(states[0], 0.0, float(epochs[-1]))
    assert np.isfinite(propagated).all()
    assert physical.metadata["propagator"] == "OEL OrbitPropagator"
    assert "Moon direct-minus-indirect" in physical.metadata["forces"]
    altered = CislunarEphemeris(
        ephemeris.times_s,
        ephemeris.moon_states_km_s * np.array([1.00001, 1.00001, 1.00001, 1.0, 1.0, 1.0]),
        ephemeris.sun_states_km_s,
        source="changed lunar control",
    )
    altered_model = CislunarEphemerisONP(altered, float(epochs[-1]), integrator="rk4", numeric_backend="python")
    changed = altered_model.propagate(states[0], 0.0, float(epochs[-1]))
    assert np.linalg.norm(propagated - changed) > 1e-8


def test_matrix_reuses_prior_noise_and_availability_for_matched_and_mismatched_cases():
    epochs, ephemeris, states = _fixture()
    availability = [True, True, False, True, True]
    result = run_cislunar_model_matrix(
        epochs_s=epochs,
        initial_states_earth_centered=states,
        ephemeris=ephemeris,
        fit_through_s=1200.0,
        seed=41,
        availability=availability,
    )
    assert set(result["reports"]) == {"matched_ephemeris", "mismatched_cr3bp", "matched_cr3bp", "mismatched_ephemeris"}
    controls = result["controls"]
    assert controls["observation_seed"] == 41
    assert controls["availability"] == availability
    assert result["reports"]["matched_ephemeris"]["spacecraft"]["first"]["position_max_km"] == 0.0
    assert result["reports"]["matched_cr3bp"]["spacecraft"]["first"]["position_max_km"] == 0.0
    assert result["reports"]["mismatched_cr3bp"]["spacecraft"]["first"]["position_max_km"] > 1.0
    assert result["reports"]["mismatched_cr3bp"]["observations"]["holdout"]["count"] == 2


def test_independent_observation_seed_is_a_real_control():
    epochs, ephemeris, states = _fixture()
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    physical = CislunarEphemerisONP(ephemeris, float(epochs[-1]), integrator="rk4", numeric_backend="python")
    histories = []
    for state in states:
        histories.append(
            np.asarray(
                [
                    alignment.earth_centered_to_barycentric(
                        physical.propagate(state, 0.0, float(t)), ephemeris, float(t)
                    )
                    for t in epochs
                ]
            )
        )
    one = generate_crosslink_observations(epochs, histories[0], histories[1], seed=17)
    same = generate_crosslink_observations(epochs, histories[0], histories[1], seed=17)
    different = generate_crosslink_observations(epochs, histories[0], histories[1], seed=18)
    np.testing.assert_array_equal(one.observed, same.observed)
    assert not np.array_equal(one.observed, different.observed)


def test_invalid_ephemeris_coverage_and_invalid_system_are_rejected():
    epochs, ephemeris, states = _fixture()
    with pytest.raises(ValueError, match="outside"):
        ephemeris.state_at(float(epochs[-1] + 1.0))
    with pytest.raises(ValueError, match="CR3BP"):
        # Constructing with a non-Earth-Moon system is rejected by the
        # CircularEarthMoon owner when the matrix is evaluated.
        run_cislunar_model_matrix(
            epochs_s=epochs,
            initial_states_earth_centered=states,
            ephemeris=ephemeris,
            fit_through_s=1200.0,
            system=type(EARTH_MOON_CR3BP)(name="not_earth_moon"),
        )


def test_shared_crosslinks_reach_the_actual_joint_cr3bp_estimator_and_preserve_ambiguity():
    epochs = np.arange(0.0, 4801.0, 600.0)
    ephemeris = CislunarEphemeris.synthetic(epochs)
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    physical_states = (
        np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]),
        np.array([7200.0, 0.0, 0.0, 0.0, 7.4, 0.0]),
    )
    native = tuple(
        alignment.to_rotating(alignment.earth_centered_to_barycentric(state, ephemeris, 0.0))
        for state in physical_states
    )
    circular = __import__("sim.estimation.od_dynamics", fromlist=["CircularEarthMoon"]).CircularEarthMoon(
        float(epochs[-1])
    )
    histories = tuple(
        np.asarray(
            [alignment.from_rotating(circular.propagate(state, 0.0, float(time)), float(time)) for time in epochs]
        )
        for state in native
    )
    observations = generate_crosslink_observations(
        epochs,
        histories[0],
        histories[1],
        sigma_range_km=0.1,
        sigma_range_rate_km_s=1.0e-4,
        seed=8,
    )
    prior = np.concatenate(native) + np.tile([0.1, -0.1, 0.05, 1.0e-5, -1.0e-5, 2.0e-5], 2)
    covariance = np.diag([100.0**2] * 3 + [0.01**2] * 3 + [100.0**2] * 3 + [0.01**2] * 3)
    report = fit_shared_crosslink_forecast(
        model=CislunarCR3BP(float(epochs[-1]), numeric_backend="rust"),
        prior_state_native=prior,
        prior_covariance=covariance,
        observations=observations,
        fit_through_s=2400.0,
        truth_state_native=np.concatenate(native),
        max_nfev=20,
    )
    assert report["solver"]["success"] is True
    assert report["observations"]["holdout"]["count"] == 4
    assert report["observability"]["ambiguity_status"] in {"locally_observable", "prior_dominated_or_ambiguous"}
    assert report["controls"]["future_data_excluded"] is True


def test_cartesian_anchor_packet_is_shared_and_closes_absolute_states():
    epochs = np.arange(0.0, 1801.0, 300.0)
    model = CislunarCR3BP(float(epochs[-1]), numeric_backend="python")
    first = np.array([180000.0, 12000.0, 5000.0, -0.02, 0.72, 0.01])
    second = np.array([185000.0, -9000.0, -3000.0, 0.03, 0.69, -0.02])
    joint = np.concatenate((first, second))
    joint_history = np.asarray([model.state_at(joint, float(t)) for t in epochs])
    histories = (joint_history[:, :6], joint_history[:, 6:12])
    packet = generate_absolute_tracking_observations(
        epochs, histories[0], histories[1], sigma_position_km=0.05, seed=44, include_velocity=False
    )
    rows = absolute_tracking_observation_set(packet)
    assert rows.requested_count == 14 and len(rows.observations) == 14
    prior = np.concatenate((first, second)) + np.tile([2.0, -1.0, 0.5, 1e-4, -2e-4, 1e-4], 2)
    covariance = np.diag([25.0**2] * 3 + [0.01**2] * 3 + [25.0**2] * 3 + [0.01**2] * 3)
    result = __import__("sim.estimation.cislunar_od", fromlist=["fit_cislunar_joint_od"]).fit_cislunar_joint_od(
        model, prior, covariance, rows, estimate_clocks=False, max_nfev=40
    )
    assert result.batch.success
    assert result.data_rank == 12
    assert np.linalg.norm(result.state - np.concatenate((first, second))) < 0.5


def test_model_adequacy_recommends_ephemeris_for_mismatch():
    epochs, ephemeris, states = _fixture()
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    physical = CislunarEphemerisONP(ephemeris, float(epochs[-1]), integrator="rk4", numeric_backend="python")
    histories = tuple(
        np.asarray(
            [
                alignment.to_rotating(
                    alignment.earth_centered_to_barycentric(physical.propagate(s, 0.0, float(t)), ephemeris, float(t)),
                    float(t),
                )
                for t in epochs
            ]
        )
        for s in states
    )
    anchors = generate_absolute_tracking_observations(
        epochs, histories[0], histories[1], sigma_position_km=0.01, seed=7, add_noise=False
    )
    inconsistent = anchors.observed.copy()
    inconsistent[1, 0, 0] += 1.0
    anchors = replace(anchors, observed=inconsistent)
    report = fit_shared_crosslink_forecast(
        model=CislunarCR3BP(float(epochs[-1]), numeric_backend="python"),
        prior_state_native=np.concatenate((histories[0][0], histories[1][0])),
        prior_covariance=np.diag([10.0**2] * 3 + [0.1**2] * 3 + [10.0**2] * 3 + [0.1**2] * 3),
        observations=generate_crosslink_observations(epochs, histories[0], histories[1], add_noise=False),
        absolute_tracking=anchors,
        fit_through_s=1200.0,
        max_nfev=10,
    )
    assert report["model_adequacy"]["status"] == "model_mismatch"
    assert report["model_adequacy"]["recommendation"] == "use_ephemeris"


def test_physical_fit_adapter_matches_frozen_frame_mapping_and_caches_epochs():
    epochs, ephemeris, states = _fixture()
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    adapter = cislunar_ephemeris_fit_model(
        ephemeris,
        alignment,
        duration_s=float(epochs[-1]),
        integrator="rk4",
        adaptive_atol=1.0e-12,
        adaptive_rtol=1.0e-11,
    )
    native = tuple(
        alignment.to_rotating(alignment.earth_centered_to_barycentric(state, ephemeris, 0.0)) for state in states
    )
    joint = np.concatenate(native)
    mapped = adapter.states_at(joint, (0.0, 600.0, 600.0))
    direct = tuple(
        alignment.to_rotating(
            alignment.earth_centered_to_barycentric(adapter.physical.propagate(state, 0.0, 600.0), ephemeris, 600.0),
            600.0,
        )
        for state in states
    )
    np.testing.assert_allclose(mapped[0], joint, rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(mapped[1][:6], direct[0], rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(mapped[1][6:12], direct[1], rtol=0.0, atol=1.0e-10)
    np.testing.assert_array_equal(mapped[1], mapped[2])
    assert not np.shares_memory(mapped[1], mapped[2])


def test_physical_fit_uses_only_eligible_absolute_measurements():
    epochs, eph, _ = _fixture()
    frame = FrozenCircularAlignment.from_ephemeris(eph)
    model = cislunar_ephemeris_fit_model(eph, frame, adaptive_rtol=1e-11, adaptive_atol=1e-12)
    x = np.array([310000.0, 1200.0, 50000.0, -0.1, 0.2, 0.3, 395000.0, 1300.0, -65000.0, 0.2, -0.2, 0.1])
    states = np.array(model.states_at(x, epochs))
    links = generate_crosslink_observations(epochs, states[:, :6], states[:, 6:], add_noise=False)
    anchors = generate_absolute_tracking_observations(
        epochs, states[:, :6], states[:, 6:], add_noise=False, sigma_position_km=0.01, include_velocity=True
    )

    def estimate(packet, crosslinks=links):
        return fit_shared_crosslink_forecast(
            model=model,
            prior_state_native=x,
            prior_covariance=np.eye(12),
            observations=crosslinks,
            absolute_tracking=packet,
            fit_through_s=1200.0,
            require_absolute_observability=True,
        )

    fit = estimate(anchors)
    assert fit["model"] == "earth_onp_third_body"
    assert fit["qualification_status"] == "adequate"
    corrupted = links.observed.copy()
    corrupted[epochs > 1200, 0] += 1
    failed = estimate(anchors, replace(links, observed=corrupted))
    assert failed["qualification_status"] == "holdout_failed"
    assert failed["model_adequacy"] == fit["model_adequacy"]
    assert failed["solver"] == fit["solver"]
    altered = anchors.observed.copy()
    altered[epochs > 1200.0] += 200.0
    assert estimate(replace(anchors, observed=altered)) == fit
    assert (
        estimate(replace(anchors, available=epochs > 1200.0))["qualification_status"]
        == "blocked_insufficient_absolute_observability"
    )


def test_physical_transition_at_fractional_epochs_uses_native_force_plan():
    _, ephemeris, states = _fixture()
    native = CislunarEphemerisONP(ephemeris, 600., integrator="rk4")
    reference = CislunarEphemerisONP(ephemeris, 600., integrator="rk4", numeric_backend="python")
    x, phi = native.transition(states[0], 25.25, 85.5)
    baseline, stm = reference.transition(states[0], 25.25, 85.5)
    assert native.propagator.last_numeric_path == "rust_native_force_plan"
    np.testing.assert_allclose(x, baseline, rtol=0., atol=2.e-9)
    np.testing.assert_allclose(phi, stm, rtol=1.e-6, atol=1.e-6)


def test_frozen_alignment_rejects_axis_scaling_that_breaks_the_inverse():
    # A four-ppm stretch creates a round-trip error of over 3 km at lunar distance.
    with pytest.raises(ValueError, match="orthonormal"):
        FrozenCircularAlignment(0.0, np.diag([1.000004, 1.0, 1.0]), EARTH_MOON_CR3BP.mean_motion_rad_s)

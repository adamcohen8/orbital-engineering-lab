"""Synthetic Mars OD controls for the v1.6 planetary extension."""

import numpy as np
import pytest

from sim.estimation import CartesianEstimate
from sim.estimation.mars_od import (
    MarsTrackingObservation,
    compare_mars_force_models,
    filter_mars_tracking,
    fit_mars_tracking,
    generate_mars_observations,
    independent_point_mass_propagation,
    mars_od_model,
    mars_surface_site,
    predict_mars_observation,
    score_mars_holdout,
    station_uncertainty_sensitivity,
    synthetic_earth_station_site,
)

TRUTH = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])


def _prior(model):
    covariance = np.diag([0.5**2] * 3 + [5.0e-4**2] * 3)
    return CartesianEstimate(
        model.frame(0.0),
        TRUTH + np.array([0.25, -0.15, 0.12, 2.0e-4, -1.0e-4, 3.0e-4]),
        covariance,
    )


def test_point_mass_matches_independent_two_body_control():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    epochs = (0.0, 300.0, 600.0)
    independent = independent_point_mass_propagation(model, TRUTH, epochs)
    native = tuple(model.propagate(TRUTH, 0.0, epoch) for epoch in epochs)
    errors = [np.linalg.norm(a - b) for a, b in zip(independent, native, strict=True)]
    assert errors[1] < 1.0e-6
    assert errors[2] < 1.0e-5


def test_gmm_force_sensitivity_and_rotation_are_explicit():
    point = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    gmm = mars_od_model(duration_s=1200.0, gravity_model="gmm2b_static", max_degree=8, initial_state=TRUTH)
    report = compare_mars_force_models(point, gmm, TRUTH, (0.0, 300.0, 600.0))
    assert max(report.component_rms_km_s2.values()) > 0.0
    station = mars_surface_site(gmm, "surface", latitude_deg=12.0, longitude_deg=180.0)
    first = predict_mars_observation(gmm, TRUTH, station, 300.0, "angles", require_visible=False)
    assert station.metadata["rotation_frame"] in {"IAU1991_MARS", "IAU2000_MARS"}
    assert np.all(np.isfinite(first.value))


def test_mars_tracking_batch_withheld_station_and_filters():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    earth = synthetic_earth_station_site(coverage_s=(0.0, 1200.0))
    surface = mars_surface_site(model, "surface", latitude_deg=12.0, longitude_deg=180.0)
    sites = (earth, surface)
    epochs = (300.0, 450.0, 600.0, 750.0, 900.0, 1050.0)
    observations = generate_mars_observations(
        model,
        TRUTH,
        sites,
        epochs,
        kinds=("range", "doppler"),
        sigmas={"range": 0.02, "doppler": 2.0e-3},
        seed=160001,
    )
    site_map = {site.name: site for site in sites}
    fit_rows = tuple(row for row in observations if row.site == earth.name)
    holdout_rows = tuple(row for row in observations if row.site == surface.name)
    fit = fit_mars_tracking(model, _prior(model), fit_rows, site_map, max_nfev=30)
    assert fit.success
    assert np.linalg.norm(fit.posterior.state - TRUTH) < 2.0
    score = score_mars_holdout(model, fit, holdout_rows, site_map)
    assert score["count"] > 0
    assert np.isfinite(score["whitened_rms"])
    ekf = filter_mars_tracking(model, _prior(model), observations, site_map, estimator="ekf")
    ukf = filter_mars_tracking(model, _prior(model), observations, site_map, estimator="ukf")
    assert len(ekf.filtered) == len(observations) + 1
    assert len(ukf.smoothed) == len(observations) + 1
    assert all(np.all(np.isfinite(row.state)) for row in (*ekf.filtered, *ukf.smoothed))
    assert np.all(np.isfinite(ekf.normalized_innovations[-1]))


def test_generation_reuses_one_shot_epoch_iterable_for_every_site():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    sites = (
        synthetic_earth_station_site("earth-a", coverage_s=(0.0, 1200.0)),
        synthetic_earth_station_site("earth-b", position_km=(21000.0, -10000.0, 6000.0), coverage_s=(0.0, 1200.0)),
    )
    rows = generate_mars_observations(
        model,
        TRUTH,
        sites,
        (epoch for epoch in (300.0, 600.0)),
        kinds=("range",),
        add_noise=False,
    )
    assert [(row.site, row.epoch_s) for row in rows] == [
        ("earth-a", 300.0),
        ("earth-a", 600.0),
        ("earth-b", 300.0),
        ("earth-b", 600.0),
    ]


def test_batch_wraps_azimuth_at_the_branch_cut_and_honors_prior_epoch():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    site = synthetic_earth_station_site(
        "earth", position_km=(20000.0, 0.0, 6000.0), velocity_km_s=(0.0, 0.0, 0.0), coverage_s=(0.0, 1200.0)
    )
    angle = predict_mars_observation(model, TRUTH, site, 300.0, "angles", require_visible=False)
    wrapped = MarsTrackingObservation(
        "wrapped-angle",
        site.name,
        300.0,
        "angles",
        (angle.value[0] - 2.0 * np.pi, angle.value[1]),
        np.diag([1.0e-4**2, 1.0e-4**2]),
    )
    prior = _prior(model)
    fit = fit_mars_tracking(model, prior, (wrapped,), (site,), max_nfev=1)
    assert fit.evidence.initial_cost < 1.0

    prior_epoch = 300.0
    state_at_prior = model.propagate(TRUTH, 0.0, prior_epoch)
    later = predict_mars_observation(
        model, state_at_prior, site, 600.0, "range", state_epoch_s=prior_epoch
    )
    later_row = MarsTrackingObservation(
        "later-range", site.name, 600.0, "range", later.value, [[0.01**2]]
    )
    shifted_prior = CartesianEstimate(
        model.frame(prior_epoch), state_at_prior, np.diag([0.5**2] * 3 + [5.0e-4**2] * 3)
    )
    shifted_fit = fit_mars_tracking(model, shifted_prior, (later_row,), (site,), max_nfev=1)
    assert shifted_fit.evidence.initial_cost < 1.0e-12
    assert shifted_fit.posterior.frame.elapsed_s == prior_epoch


def test_holdout_score_reuses_fitted_maneuver_parameter():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    site = synthetic_earth_station_site("earth", coverage_s=(0.0, 1200.0))
    maneuver_epoch = 600.0
    maneuver = np.array([0.0, 2.0e-3, 0.0])
    state_after_maneuver = model.propagate(TRUTH, 0.0, maneuver_epoch)
    state_after_maneuver[3:] += maneuver
    fit_rows = []
    for epoch in (300.0, 450.0, 600.0, 750.0, 900.0, 1050.0):
        state = (
            model.propagate(TRUTH, 0.0, epoch)
            if epoch <= maneuver_epoch
            else model.propagate(state_after_maneuver, maneuver_epoch, epoch)
        )
        prediction = predict_mars_observation(
            model, state, site, epoch, "range", light_time=False, state_epoch_s=epoch
        )
        fit_rows.append(
            MarsTrackingObservation(
                f"fit-{epoch}", site.name, epoch, "range", prediction.value, [[0.01**2]], light_time=False
            )
        )
    fit = fit_mars_tracking(
        model,
        _prior(model),
        fit_rows,
        (site,),
        estimate_parameters=("maneuver_dv_y_km_s",),
        maneuver_epoch_s=maneuver_epoch,
        max_nfev=30,
    )
    holdout_state = model.propagate(state_after_maneuver, maneuver_epoch, 1100.0)
    holdout_prediction = predict_mars_observation(
        model, holdout_state, site, 1100.0, "range", light_time=False, state_epoch_s=1100.0
    )
    holdout = MarsTrackingObservation(
        "holdout", site.name, 1100.0, "range", holdout_prediction.value, [[0.01**2]], light_time=False
    )
    score = score_mars_holdout(model, fit, (holdout,), (site,))
    assert fit.parameter_values["maneuver_dv_y_km_s"] == pytest.approx(2.0e-3, abs=2.0e-4)
    assert score["whitened_rms"] < 1.0


def test_occulted_surface_pass_and_wrong_rotation_controls():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    occulted = mars_surface_site(model, "occulted", latitude_deg=12.0, longitude_deg=35.0)
    with pytest.raises(ValueError, match="occulted"):
        predict_mars_observation(model, TRUTH, occulted, 300.0, "range")
    # A static, incorrectly rotated endpoint is accepted as a geometry input,
    # but its predicted angle is measurably different from the native site.
    native = mars_surface_site(model, "native", latitude_deg=12.0, longitude_deg=180.0)
    wrong = synthetic_earth_station_site(
        "wrong-rotation",
        position_km=native.body_fixed_position_km,
        velocity_km_s=(0.0, 0.0, 0.0),
        coverage_s=(0.0, 1200.0),
    )
    native_prediction = predict_mars_observation(model, TRUTH, native, 300.0, "angles", require_visible=False)
    wrong_prediction = predict_mars_observation(model, TRUTH, wrong, 300.0, "angles", require_visible=False)
    assert np.linalg.norm(native_prediction.value - wrong_prediction.value) > 1.0e-4


def test_missing_correction_and_station_offset_controls():
    model = mars_od_model(duration_s=1200.0, gravity_model="point_mass", initial_state=TRUTH)
    site = synthetic_earth_station_site(coverage_s=(0.0, 1200.0))
    prediction = predict_mars_observation(model, TRUTH, site, 300.0, "range")
    with pytest.raises(ValueError, match="GEOMETRIC"):
        MarsTrackingObservation("bad", site.name, 300.0, "range", prediction.value, [[0.01**2]], corrections="MISSING")
    row = MarsTrackingObservation("good", site.name, 300.0, "range", prediction.value, [[0.01**2]])
    sensitivity = station_uncertainty_sensitivity(model, TRUTH, row, site, (0.1, 0.0, 0.0))
    assert sensitivity["measurement_delta_norm"] > 0.0

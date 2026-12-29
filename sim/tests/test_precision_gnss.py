"""Supported precision GNSS process profiles and native forecasts."""

from __future__ import annotations

import copy
import hashlib
import json
import runpy
from dataclasses import replace

import numpy as np
import pytest

from sim.estimation.precision_gnss import (
    GNSSProcessNoiseProfile,
    PrecisionGNSSConfig,
    apply_process_noise,
    forecast_precision_gnss,
    recover_precision_gnss,
)

_DEMO = runpy.run_path("examples/tracking_od/spaceborne_gnss.py")


def test_profile_round_trip_and_swarm_calibration_conversion():
    profile = GNSSProcessNoiseProfile(
        spectral_density_km2_s3=(3.0e-16, 4.0e-16, 5.0e-16),
        training_count=143,
        training_digest="a" * 64,
    )
    restored = GNSSProcessNoiseProfile.from_mapping(profile.to_mapping(include_digest=True))
    assert restored == profile
    assert restored.digest == profile.digest
    calibration = {
        "development_count": 143,
        "models": {"pooled_joint": {"weights": [1.0, 1.0, 2.0, 3.0, 0.5]}},
    }
    converted = GNSSProcessNoiseProfile.from_swarm_calibration(calibration)
    assert converted.spectral_density_km2_s3 == pytest.approx((2.0e-12,) * 3)
    axis = GNSSProcessNoiseProfile.from_swarm_calibration(calibration, axis_policy="eci")
    assert axis.spectral_density_km2_s3 == pytest.approx((1.0e-12, 2.0e-12, 3.0e-12))
    signed = dict(
        calibration,
        sha256=hashlib.sha256(json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    )
    assert GNSSProcessNoiseProfile.from_swarm_calibration(signed).training_digest == converted.training_digest
    with pytest.raises(ValueError, match="digest"):
        GNSSProcessNoiseProfile.from_swarm_calibration(dict(calibration, sha256="f" * 64))
    equivalent = dict(calibration)
    equivalent.pop("development_count")
    equivalent["n"] = 143
    assert GNSSProcessNoiseProfile.from_swarm_calibration(equivalent).training_count == 143
    zero = GNSSProcessNoiseProfile(spectral_density_km2_s3=(0.0, 0.0, 0.0))
    assert zero.scaled(0.0).spectral_density_km2_s3 == (0.0, 0.0, 0.0)


def test_profile_rejects_digest_and_frame_drift():
    profile = GNSSProcessNoiseProfile(spectral_density_km2_s3=(1.0e-14,) * 3)
    mapping = profile.to_mapping(include_digest=True)
    mapping["frame"] = "RTN"
    with pytest.raises(ValueError, match="ECI"):
        GNSSProcessNoiseProfile.from_mapping(mapping)
    mapping = profile.to_mapping(include_digest=True)
    mapping["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="digest"):
        GNSSProcessNoiseProfile.from_mapping(mapping)


def test_apply_process_noise_does_not_mutate_onp_owner():
    rows, product, orbit, _ = _DEMO["fixture"](("G",))
    original_density = orbit.spectral_density.copy()
    profile = GNSSProcessNoiseProfile(spectral_density_km2_s3=(2.0e-14, 3.0e-14, 4.0e-14))
    updated = apply_process_noise(orbit, profile)
    np.testing.assert_array_equal(orbit.spectral_density, original_density)
    np.testing.assert_allclose(updated.spectral_density, profile.spectral_density_km2_s3)
    assert updated.identity()["model"]["gnss_process_noise_profile"]["sha256"] == profile.digest
    assert rows and product


def test_precision_receiver_fit_and_future_forecast_preserve_holdout():
    rows, product, orbit, truth = _DEMO["fixture"](("G",))
    rotation = _DEMO["rotation"]
    profile = GNSSProcessNoiseProfile(spectral_density_km2_s3=(2.0e-14,) * 3)
    config = PrecisionGNSSConfig(profile=profile, mode="code", systems=("G",), max_gap_s=15.0)
    result = recover_precision_gnss(rows, product, orbit, rotation, fit_count=13, config=config)
    assert result["precision_gnss"]["profile_sha256"] == profile.digest
    assert all(
        record["time_s"] <= result["forecast_origin_gps_s"] - rows[0]["tag"] + 1e-12 for record in result["records"]
    )
    forecast = forecast_precision_gnss(result, orbit, [130.0, 140.0], profile=profile)
    assert forecast["measurement_assimilated"] is False
    assert forecast["process_noise_applied"] is True
    assert forecast["states"][-1][:6] == pytest.approx(truth[-1].tolist(), abs=1.0e-5)
    baseline = recover_precision_gnss(
        rows,
        product,
        orbit,
        rotation,
        fit_count=13,
        config=PrecisionGNSSConfig(profile=GNSSProcessNoiseProfile(spectral_density_km2_s3=(1.0e-18,) * 3)),
    )
    base_forecast = forecast_precision_gnss(baseline, orbit, [140.0])
    assert np.trace(np.asarray(forecast["covariances"][-1])) > np.trace(np.asarray(base_forecast["covariances"][-1]))
    with pytest.raises(ValueError, match="follow"):
        forecast_precision_gnss(result, orbit, [120.0], profile=profile)
    with pytest.raises(ValueError, match="does not match"):
        forecast_precision_gnss(
            result,
            orbit,
            [130.0],
            profile=GNSSProcessNoiseProfile(spectral_density_km2_s3=(3.0e-14,) * 3),
        )


def test_precision_wrapper_matches_native_gnss_fit_and_rejects_force_drift():
    from sim.estimation.gnss_od import recover

    rows, product, orbit, _ = _DEMO["fixture"](("G",))
    rotation = _DEMO["rotation"]
    profile = GNSSProcessNoiseProfile(spectral_density_km2_s3=(2.0e-14,) * 3)
    wrapped = recover_precision_gnss(rows, product, orbit, rotation, fit_count=13, profile=profile)
    direct = recover(
        rows,
        product,
        apply_process_noise(orbit, profile),
        rotation,
        fit_count=13,
        mode="code",
        systems=("G",),
        max_gap_s=15.0,
    )
    assert wrapped["holdout"] == direct["holdout"]
    assert wrapped["precision_gnss"]["config"]["profile"]["sha256"] == profile.digest
    altered = apply_process_noise(orbit, profile)
    altered.model_identity["test_force_drift"] = True
    with pytest.raises(ValueError, match="force model"):
        forecast_precision_gnss(wrapped, altered, [130.0], profile=profile)


def test_precision_gnss_forecast_binds_physical_inputs_without_manual_model_labels():
    from sim.dynamics.orbit.propagator import j2_plugin

    rows, product, orbit, _ = _DEMO["fixture"](("G",))
    result = recover_precision_gnss(rows, product, orbit, _DEMO["rotation"], fit_count=13)
    forecast_precision_gnss(result, orbit, [180.0])
    changed = copy.copy(orbit)
    changed.context = replace(orbit.context, mu_km3_s2=390000.0)
    with pytest.raises(ValueError, match="force model"):
        forecast_precision_gnss(result, changed, [180.0])
    changed = copy.copy(orbit)
    changed.propagator = replace(orbit.propagator, plugins=[j2_plugin])
    with pytest.raises(ValueError, match="force model"):
        forecast_precision_gnss(result, changed, [180.0])
    orbit.model_identity["new_force"] = True
    with pytest.raises(ValueError, match="force model"):
        forecast_precision_gnss(result, orbit, [180.0])


@pytest.mark.parametrize("override_zero", [False, True])
def test_precision_gnss_forecast_reports_applied_orbit_noise(override_zero):
    rows, product, orbit, _ = _DEMO["fixture"](("G",))
    orbit.spectral_density[:] = (1.0e-12, 0.0, 0.0)
    profile = GNSSProcessNoiseProfile((0.0,) * 3) if override_zero else None
    result = recover_precision_gnss(rows, product, orbit, _DEMO["rotation"], fit_count=13, profile=profile)
    forecast = forecast_precision_gnss(result, orbit, [130.0, 140.0])
    assert forecast["profile_sha256"] == (profile.digest if profile is not None else None)
    assert forecast["process_noise_applied"] is (not override_zero)

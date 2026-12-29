"""Radio propagation boundary checks against the ITU-R recommendations."""

import numpy as np
import pytest

from sim.pro_communications.atmosphere import (
    p618_14_scintillation_fade_depth,
    p838_3_specific_rain_attenuation,
)
from sim.pro_communications.availability import (
    evaluate_statistical_aggregate_availability,
    evaluate_statistical_rain_availability,
)
from sim.pro_communications.contracts import AtmosphericProfile


def test_p618_rejects_ambiguous_inversion_and_retains_unique_crossings() -> None:
    profile = AtmosphericProfile(
        profile_id="rain", rain_model="itu-r-p.618-14-declared-r0.01",
        rainfall_rate_mm_h=100.0, rain_height_km=5.0, station_latitude_deg=0.0,
    )
    kwargs = dict(carrier_frequency_hz=20e9, elevation_rad=np.deg2rad(10.0))
    rain = evaluate_statistical_rain_availability(profile, clear_sky_margin_db=104.0, **kwargs)
    aggregate = evaluate_statistical_aggregate_availability(
        profile, clear_path_margin_db=104.0, median_wet_refractivity_n_units=60.0,
        antenna_diameter_m=1.0, antenna_efficiency=0.65, **kwargs,
    )
    for result, loss in ((rain, rain.rain_attenuation_db), (aggregate, aggregate.total_attenuation_db)):
        assert np.count_nonzero(np.diff(loss > 104.0)) == 2
        assert result.disposition == "ambiguous_p618_attenuation_threshold"
        assert result.availability_percentage is None
    unique = evaluate_statistical_rain_availability(
        profile, clear_sky_margin_db=rain.rain_attenuation_db[150], **kwargs
    )
    assert unique.estimated_rain_outage_percentage == pytest.approx(rain.exceedance_percentage[150])


def test_p618_scintillation_antenna_averaging_cutoff() -> None:
    # ITU-R P.618-14 (08/2023) section 2.4.1, step 6, equations (43)-(46).
    # At zenith these dishes give x = 6.99467, 7.00067 and 9.13590.
    # The rounded constants in (45) still give a positive radicand for the
    # middle case, but step 6 explicitly sets the cutoff at x >= 7.0.
    with np.errstate(invalid="raise"):
        for diameter in (21.0, 21.009, 24.0):
            fade = p618_14_scintillation_fade_depth(
                20.0,
                elevation_deg=np.array([[30.0], [90.0]]),
                exceedance_percentage=np.array([0.1, 1.0, 5.0]),
                median_wet_refractivity_n_units=60.0,
                antenna_diameter_m=diameter,
                antenna_efficiency=0.65,
            )
            assert fade.shape == (2, 3)
            assert np.all(fade[0] > 0.0)
            if diameter == 21.0:
                assert np.all(fade[1] > 0.0)
            else:
                np.testing.assert_array_equal(fade[1], 0.0)


def test_p618_large_dish_still_counts_rain_in_aggregate_availability() -> None:
    atmosphere = AtmosphericProfile(
        profile_id="rain",
        rain_model="itu-r-p.618-14-declared-r0.01",
        rainfall_rate_mm_h=30.0,
        rain_height_km=3.0,
        station_latitude_deg=45.0,
    )
    with np.errstate(invalid="raise"):
        result = evaluate_statistical_aggregate_availability(
            atmosphere,
            carrier_frequency_hz=20e9,
            elevation_rad=np.pi / 2,
            clear_path_margin_db=5.0,
            median_wet_refractivity_n_units=60.0,
            antenna_diameter_m=24.0,
            antenna_efficiency=0.65,
            points=31,
        )
    np.testing.assert_array_equal(result.scintillation_fade_depth_db, 0.0)
    assert np.all(result.rain_attenuation_db > 0.0)
    np.testing.assert_allclose(result.total_attenuation_db, result.rain_attenuation_db, rtol=1e-14)
    assert result.availability_percentage is not None


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_p838_rain_rate_sweep_matches_published_horizontal_and_vertical_coefficients(backend: str) -> None:
    # ITU-R P.838-3 (03/2005), equation (1) and Table 5, 20 GHz row.
    # A horizontal path with 0/90 degree tilt isolates the two tabulated
    # polarizations without using the model's coefficient functions.
    rates = np.array([0.0, 1.0, 10.0, 100.0])
    specific = p838_3_specific_rain_attenuation(
        20.0,
        rain_rate_mm_h=rates,
        elevation_deg=0.0,
        polarization_tilt_deg=np.array([[0.0], [90.0]]),
        numeric_backend=backend,
    )
    assert specific.shape == (2, 4)
    k = np.array([[0.09164], [0.09611]])
    alpha = np.array([[1.0568], [0.9847]])
    # Bound each coefficient by half a printed unit. All nonzero rates
    # are >= 1 mm/h, so attenuation is nondecreasing in both coefficients.
    assert np.all(specific >= (k - 0.000005) * rates ** (alpha - 0.00005))
    assert np.all(specific <= (k + 0.000005) * rates ** (alpha + 0.00005))


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_p676_slant_uses_current_contents_at_same_path(tmp_path, monkeypatch, backend):
    from sim.pro_communications.atmosphere import p676_13_slant_attenuation

    path = tmp_path / "coefficients.txt"
    monkeypatch.setenv("OEL_P676_ANNEX2_PART1", str(path))
    kwargs = dict(
        elevation_deg=30.0, total_pressure_hpa=1013.25, temperature_k=288.15,
        water_vapour_density_g_m3=7.5, numeric_backend=backend,
    )
    for height in (4, 8):
        path.write_text("".join(f"{1 + i / 2} {height} 0 0 0\n" for i in range(700)))
        slant = p676_13_slant_attenuation(30.0, **kwargs)
        assert slant.oxygen_effective_height_km == height
    path.unlink()
    with pytest.raises(FileNotFoundError):
        p676_13_slant_attenuation(30.0, **kwargs)

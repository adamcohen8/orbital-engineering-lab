from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from sim.estimation.deep_space_media import (
    AU_KM,
    C_M_S,
    CSPCalibration,
    MediaCorrection,
    WeatherSample,
    build_media_correction,
    chao_mapping_factors,
    dsn_complex,
    hardware_delay_seconds,
    interpolate_weather,
    ionosphere_delay_from_vertical_tec_m,
    ionosphere_group_delay_m,
    media_doppler_rate_hz,
    neutral_atmosphere_path,
    parse_csp,
    saastamoinen_troposphere_delay,
    select_csp,
    solar_plasma_column_tec_u,
    solar_plasma_delay_m,
    sum_media_legs,
    thin_shell_mapping_factor,
)

EPOCH = datetime(2008, 1, 7, 16, 0, tzinfo=timezone.utc)


def test_saastamoinen_chao_delay_and_mapping_are_physical():
    hydro, wet = chao_mapping_factors(30.0)
    assert hydro > 1.0 and wet > 1.0
    assert chao_mapping_factors(90.0) == pytest.approx((1.0, 1.0), abs=2.0e-5)
    result = saastamoinen_troposphere_delay(
        elevation_deg=30.0,
        latitude_deg=35.0,
        height_m=1000.0,
        pressure_hpa=1013.0,
        temperature_k=293.15,
        relative_humidity_percent=50.0,
    )
    assert result.zenith_hydrostatic_m > 2.0
    assert result.zenith_wet_m > 0.0
    assert result.slant_delay_m == pytest.approx(result.zenith_hydrostatic_m * hydro + result.zenith_wet_m * wet)
    assert result.delay_s == pytest.approx(result.slant_delay_m / C_M_S)


def test_iono_thin_shell_and_frequency_scaling():
    assert thin_shell_mapping_factor(90.0) == pytest.approx(1.0)
    assert thin_shell_mapping_factor(10.0) > thin_shell_mapping_factor(60.0)
    x = ionosphere_group_delay_m(10.0, 8.4e9)
    y = ionosphere_group_delay_m(10.0, 16.8e9)
    assert x == pytest.approx(4.0 * y)
    assert ionosphere_delay_from_vertical_tec_m(10.0, elevation_deg=90.0, frequency_hz=8.4e9) == pytest.approx(x)
    with pytest.raises(ValueError, match="non-negative"):
        ionosphere_group_delay_m(-1.0, 8.4e9)


def test_solar_plasma_inverse_square_model_has_independent_scaling():
    first = np.array([AU_KM, 2.0e7, 0.0])
    second = np.array([-AU_KM, 2.0e7, 0.0])
    column = solar_plasma_column_tec_u(first, second, electron_density_at_1au_cm3=5.0)
    doubled = solar_plasma_column_tec_u(first, second, electron_density_at_1au_cm3=10.0)
    assert column > 0.0
    assert doubled == pytest.approx(2.0 * column)
    assert solar_plasma_delay_m(first, second, frequency_hz=8.4e9) > 0.0
    with pytest.raises(ValueError, match="impact"):
        solar_plasma_column_tec_u([AU_KM, 0.0, 0.0], [-AU_KM, 0.0, 0.0])


def test_solar_plasma_geometry_is_stable_for_large_near_radial_endpoints():
    first = np.array([1.0e15, 2.0e6, 0.0])
    second = np.array([1.0e15 + 1.0e9, 2.0e6, 0.0])
    column = solar_plasma_column_tec_u(first, second, minimum_impact_parameter_km=1.0e3)
    impact = 2.0e6
    along = 1.0e15
    length = 1.0e9
    angle = np.arctan2(impact * length, impact**2 + along * (along + length))
    expected = 5.0 * 1.0e6 * AU_KM**2 * 1000.0 * angle / impact / 1.0e16
    assert column == pytest.approx(expected, rel=1.0e-12)


def test_weather_interpolation_is_time_ordered_and_age_bounded():
    records = (
        WeatherSample(EPOCH - timedelta(minutes=10), 1000.0, 290.0, 40.0, 10),
        WeatherSample(EPOCH + timedelta(minutes=10), 1020.0, 294.0, 60.0, 10),
    )
    middle = interpolate_weather(records, EPOCH, station_complex=10, maximum_age_s=700.0)
    assert middle.pressure_hpa == pytest.approx(1010.0)
    assert middle.temperature_k == pytest.approx(292.0)
    assert middle.relative_humidity_percent == pytest.approx(50.0)
    with pytest.raises(ValueError, match="maximum_age"):
        interpolate_weather(records, EPOCH + timedelta(hours=2), station_complex=10, maximum_age_s=100.0)
    exact = interpolate_weather(records, EPOCH - timedelta(minutes=10), station_complex=10, maximum_age_s=0.0)
    assert exact.pressure_hpa == pytest.approx(1000.0)
    mixed = records + (WeatherSample(EPOCH - timedelta(minutes=10), 900.0, 280.0, 30.0, 40),)
    with pytest.raises(ValueError, match="station_complex is required"):
        interpolate_weather(mixed, EPOCH, maximum_age_s=700.0)


def test_csp_parser_and_selection_preserve_scope_and_frequency_units(tmp_path):
    text = """
FITSIG = 0.12
ADJUST(CHPART) BY DCONST(0.25) MODEL(CHPART) FROM (08-007,15:00:00) TO (08-007,17:00:00) DSN(C10) SCID(74). # ion
ADJUST(WET) BY DNRMPOW(0.1,0.2) MODEL(WET NUPART) FROM (08-007,15:00:00) TO (08-007,17:00:00) DSN(14).
ADJUST(DRY) BY DCONST(2.0) MODEL(DRY NUPART) FROM (08-007,15:00:00) TO (08-007,17:00:00) DSN(C10).
"""
    parsed = parse_csp(text)
    assert len(parse_csp(text.replace("ADJUST(", "ADJUST ("))) == 3
    assert len(parse_csp(text.replace("BY ", "BY"))) == 3
    source_path = tmp_path / "sample.ion"
    source_path.write_text(text, encoding="ascii")
    assert len(parse_csp(str(source_path))) == 3
    assert len(parsed) == 3
    ion = select_csp(parsed, EPOCH, 14, medium="CHPART", spacecraft_id=74)
    assert ion is not None and ion.evaluate(EPOCH) == pytest.approx(0.25)
    assert dsn_complex(14) == 10
    with pytest.raises(ValueError, match="Unterminated"):
        parse_csp("ADJUST(X) BY DCONST(1) MODEL(X) FROM (08-007,15:00:00) TO (08-007,17:00:00) DSN(C10)")
    assert parse_csp("# ADJUST(X) BY DCONST(1) MODEL(X) FROM (08-007,15:00:00) TO (08-007,17:00:00) DSN(C10).") == ()
    assert parse_csp("x" * 5000) == ()
    malformed_scid = text.replace("SCID(74)", "SCID(74.5)")
    with pytest.raises(ValueError, match="spacecraft scope"):
        parse_csp(malformed_scid)
    with pytest.raises(ValueError, match="quasar scope"):
        parse_csp(text.replace("SCID(74)", "QUASAR(123)"))
    for scope in ("C1.0", "C1e0"):
        with pytest.raises(ValueError, match="scope"):
            CSPCalibration(
                "test", "ALL", "CHPART", "CONST", EPOCH, EPOCH + timedelta(hours=1), scope, None, (1.0,)
            )
    scoped = CSPCalibration(
        "test", "ALL", "CHPART", "CONST", EPOCH, EPOCH + timedelta(hours=1), "C10", 74, (1.0,)
    )
    assert select_csp((scoped,), EPOCH, 14, medium="CHPART", spacecraft_id=None) is None
    unstable = CSPCalibration(
        "test", "ALL", "CHPART", "NRMPOW", EPOCH, EPOCH + timedelta(hours=1), "C10", None, (1.0e308, 1.0e308)
    )
    with pytest.raises(ValueError, match="non-finite"):
        unstable.evaluate(EPOCH + timedelta(hours=1))
    with pytest.raises(ValueError, match="integer"):
        dsn_complex(14.5)


def test_build_media_correction_rejects_double_application_and_sums_legs():
    weather = WeatherSample(EPOCH, 1013.0, 293.15, 50.0, 10)
    first = build_media_correction(
        EPOCH,
        station_id=14,
        frequency_hz=8.4e9,
        elevation_deg=30.0,
        latitude_deg=35.0,
        height_m=1000.0,
        weather=weather,
        vertical_tec_u=10.0,
        hardware_uplink_delay_ns=77_000.0,
    )
    second = build_media_correction(
        EPOCH,
        station_id=14,
        frequency_hz=8.4e9,
        elevation_deg=45.0,
        latitude_deg=35.0,
        height_m=1000.0,
        weather=weather,
        vertical_tec_u=10.0,
    )
    total = sum_media_legs((first, second))
    assert total.troposphere_m > first.troposphere_m
    assert total.hardware_delay_s == pytest.approx(77.0e-6)
    assert total.total_delay_s > 0.0
    with pytest.raises(ValueError, match="both"):
        build_media_correction(
            EPOCH,
            station_id=14,
            frequency_hz=8.4e9,
            elevation_deg=30.0,
            latitude_deg=35.0,
            height_m=1000.0,
            weather=weather,
            troposphere_csp=(
                CSPCalibration(
                    "test", "WET", "WET NUPART", "CONST", EPOCH, EPOCH + timedelta(hours=1), "C10", None, (1.0,)
                ),
            ),
        )
    with pytest.raises(ValueError, match="weather epoch"):
        build_media_correction(
            EPOCH + timedelta(seconds=1),
            station_id=14,
            frequency_hz=8.4e9,
            elevation_deg=30.0,
            latitude_deg=35.0,
            height_m=1000.0,
            weather=weather,
        )
    with pytest.raises(ValueError, match="station_complex"):
        build_media_correction(
            EPOCH,
            station_id=34,
            frequency_hz=8.4e9,
            elevation_deg=30.0,
            latitude_deg=35.0,
            height_m=1000.0,
            weather=weather,
        )
    with pytest.raises(ValueError, match="non-negative"):
        hardware_delay_seconds(uplink_delay_ns=-1.0)


def test_media_doppler_rate_sign_and_two_way_factor_are_explicit():
    start = MediaCorrection(8.4e9, troposphere_m=10.0, ionosphere_m=2.0)
    stop = MediaCorrection(8.4e9, troposphere_m=11.0, ionosphere_m=1.0)
    result = media_doppler_rate_hz(start, stop, interval_s=10.0)
    assert result["troposphere_hz"] < 0.0
    assert result["ionosphere_hz"] > 0.0
    doubled = media_doppler_rate_hz(start, stop, interval_s=10.0, two_way=True)
    assert doubled["total_hz"] == pytest.approx(2.0 * result["total_hz"])


@pytest.mark.parametrize("carrier_phase", [False, True])
def test_dispersive_media_advance_phase_and_delay_code(carrier_phase):
    start = MediaCorrection(8.4e9)
    stop = MediaCorrection(8.4e9, troposphere_m=2.0, ionosphere_m=4.0, solar_plasma_m=3.0, hardware_delay_s=1e-9)
    assert stop.phase_delay_s == pytest.approx(-5.0 / C_M_S + 1e-9)
    assert stop.total_delay_s == pytest.approx(9.0 / C_M_S + 1e-9)
    diagnostic = media_doppler_rate_hz(start, stop, interval_s=10, carrier_phase=carrier_phase)
    delay = stop.phase_delay_s if carrier_phase else stop.total_delay_s
    assert diagnostic["total_hz"] == pytest.approx(-8.4e9 * delay / 10)


@pytest.mark.parametrize("station,complex_id", [(24, 10), (25, 10), (26, 10), (34, 40), (54, 60)])
def test_csp_adds_seasonal_baseline_once(station, complex_id):
    assert dsn_complex(station) == complex_id

    def pair(method, wet, dry):
        return tuple(
            CSPCalibration(
                method,
                "ALL",
                medium + " NUPART",
                method,
                EPOCH - timedelta(days=1),
                EPOCH + timedelta(days=1),
                f"C{complex_id}",
                None,
                (86400.0, value) if method == "TRIG" else (value,),
            )
            for medium, value in (("WET", wet), ("DRY", dry))
        )

    seasonal = pair("TRIG", 0.08, 2.1)
    monthly = pair("CONST", 0.01, -0.05)

    def build(base, delta):
        return build_media_correction(
            EPOCH,
            station_id=station,
            frequency_hz=8.4e9,
            elevation_deg=40.0,
            troposphere_csp=delta,
            seasonal_troposphere_csp=base,
        )

    actual = build(seasonal, monthly)
    a, b = chao_mapping_factors(40.0)
    assert actual.troposphere_m == pytest.approx(2.05 * a + 0.09 * b)
    assert len(actual.sources) == 4
    for base, delta in [(seasonal, seasonal), (monthly, monthly), (seasonal, ()), (seasonal[:1], monthly)]:
        with pytest.raises(ValueError):
            build(base, delta)


def _ray(a, b, **overrides):
    settings = dict(
        equatorial_radius_km=3400.0, polar_radius_km=3380.0, scale_height_km=10.0, reference_refractivity=4e-6
    )
    return neutral_atmosphere_path(a, b, **(settings | overrides))


@pytest.mark.parametrize("distance", [0.1, 20.0, 5e8])
def test_neutral_radial_leg_uses_only_the_finite_path(distance):
    near = [3405.0, 0.0, 0.0]
    far = [3405.0 + distance, 0.0, 0.0]
    ray = _ray(near, far)
    exact = 1000.0 * 4e-6 * 10.0 * np.exp(-0.5) * -np.expm1(-distance / 10.0)
    assert ray.excess_path_m == pytest.approx(exact, rel=1.0e-10, abs=1.0e-15)
    assert ray.delay_s == ray.excess_path_m / C_M_S
    assert ray.minimum_height_km == pytest.approx(5.0)
    assert _ray(far, near) == ray


def test_neutral_oblate_limb_matches_adaptive_integration():
    from scipy.integrate import quad

    # Pole-crossing tangent. Only 80 km of the ray lie on the near side.
    z = 3380.0 * (1.0 + 8.0 / 3400.0)
    ray = _ray([-80.0, 0.0, z], [3e8, 0.0, z])

    def index(x):
        return 4e-6 * np.exp((3400.0 - np.hypot(x, 3408.0)) / 10.0)

    reference = quad(index, -80.0, 5000.0, epsabs=1e-15, epsrel=1e-12)[0]
    assert ray.minimum_height_km == pytest.approx(8.0)
    assert ray.excess_path_m == pytest.approx(1000.0 * reference, rel=1.0e-11)


def test_neutral_domain_requires_explicit_below_datum_coverage():
    a, b = [-1500.0, 3399.0, 0.0], [3e8, 3399.0, 0.0]
    with pytest.raises(ValueError, match="below"):
        _ray(a, b)
    assert _ray(a, b, minimum_valid_height_km=-2.0).excess_path_m > 0.0
    assert _ray([4100.0, 0.0, 0.0], [3e8, 0.0, 0.0]).delay_s == 0.0
    assert _ray([3400.0, 0.0, 0.0], [3e8, 0.0, 0.0], reference_refractivity=0.0).delay_s == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(scale_height_km=0.0),
        dict(reference_refractivity=-1.0),
        dict(equatorial_radius_km=np.nan),
        dict(polar_radius_km=-1.0),
        dict(minimum_valid_height_km=-3400.0),
    ],
)
def test_invalid_neutral_profile(kwargs):
    with pytest.raises(ValueError):
        _ray([3401.0, 0.0, 0.0], [3500.0, 0.0, 0.0], **kwargs)


@pytest.mark.parametrize("b", [[3401.0, 0.0, 0.0], [np.inf, 0.0, 0.0], [3400.0, 0.0]])
def test_invalid_neutral_endpoint(b):
    with pytest.raises(ValueError):
        _ray([3401.0, 0.0, 0.0], b)


def test_two_way_neutral_count_differences_both_legs():
    from sim.estimation.deep_space_tracking import (
        LegDelayCorrection,
        endpoint_from_callable,
        integrate_deep_space_doppler,
    )

    def station(name, position):
        return endpoint_from_callable(
            name, lambda t: np.array([position, 0.0, 0.0, 0.0, 0.0, 0.0]), coverage_s=(-5.0, 20.0), origin="SSB"
        )

    def delay(tx, rx, t1, t2, x1, x2):
        # Prescribed radial translation of the planet by 1 km per second.
        return _ray(x1[:3] - [t1, 0.0, 0.0], x2[:3] - [t2, 0.0, 0.0]).delay_s

    far = 3420.0 + 299792.458
    freq = 8.4e9
    count = integrate_deep_space_doppler(
        [station("tx", far), station("orbiter", 3420.0), station("rx", far)],
        0.0,
        10.0,
        frequency_segments=((-4.0, 11.0, freq),),
        frequency_epoch="transmit",
        leg_delay_correction=LegDelayCorrection("neutral", delay, source="synthetic"),
    )
    # Round trip samples the near end at t = -1 and 9 s up to sub-ns delay.
    difference = 2.0 * 0.04 * (np.exp(-1.1) - np.exp(-2.1)) / (1.0 - (1.0 / 299792.458) ** 2)
    assert count.cycles_difference == pytest.approx(-freq * difference / C_M_S, abs=1.0e-9)


def test_geometric_initialization_avoids_false_occultation_but_checks_final_ray():
    from sim.estimation.deep_space_tracking import LegDelayCorrection, endpoint_from_callable, predict_deep_space_range

    def endpoint(name, x, y, vy):
        return endpoint_from_callable(
            name, lambda t: np.array([x, y + vy * t, 0.0, 0.0, vy, 0.0]), coverage_s=(-5.0, 5.0), origin="SSB"
        )

    def limb(tx, rx, t1, t2, x1, x2):
        return _ray(x1[:3], x2[:3]).delay_s

    rx = endpoint("receiver", 299792.458, 3399.0, 0.0)
    # The simultaneous ray intersects the spheroid. At emission, the
    # spacecraft was about 3 km higher, with clear line of sight.
    tx = endpoint("craft", -500.0, 3399.0, -3.0)
    correction = LegDelayCorrection("limb", limb, initialize_geometric=True)
    result = predict_deep_space_range([tx, rx], 0.0, leg_delay_correction=correction)
    assert result.path.dynamic_delay["initialization"] == "geometric"
    assert result.path.total_delay_s > 0.0
    with pytest.raises(ValueError, match="below"):
        predict_deep_space_range([endpoint("blocked", -500.0, 3399.0, 0.0), rx], 0.0, leg_delay_correction=correction)
    with pytest.raises(ValueError, match="converge"):
        predict_deep_space_range([tx, rx], 0.0, leg_delay_correction=correction, max_iterations=2)
    with pytest.raises(ValueError, match="boolean"):
        LegDelayCorrection("limb", limb, initialize_geometric="false")


@pytest.mark.parametrize("uplinks", [None, [7.2e9, 7.2e9]])
@pytest.mark.parametrize("carriers", [[8.4e9, 32.0e9], [32.0e9, 8.4e9]])
def test_separate_downlink_doppler_preserves_common_signal_and_covariance(uplinks, carriers):
    from sim.estimation import separate_downlink_doppler

    f = np.array(carriers)
    signal = np.array([1.7e-12, -2.5e-13])
    forward = np.column_stack([f, f[0] ** 2 / f])
    cov = np.array([[1e-24, -0.3e-24], [-0.3e-24, 0.25e-24]])
    result = separate_downlink_doppler(forward @ signal, f, forward @ cov @ forward.T, uplinks_hz=uplinks)
    np.testing.assert_allclose([result.common, result.dispersive_first], signal, rtol=1e-12)
    np.testing.assert_allclose(result.covariance, cov, rtol=1e-12)
    np.testing.assert_allclose(result.jacobian_per_hz @ forward, np.eye(2), atol=1e-14)
    assert not result.covariance.flags.writeable


def test_separate_downlink_doppler_rejects_unidentifiable_or_invalid_inputs():
    from sim.estimation import separate_downlink_doppler

    with pytest.raises(ValueError, match="common uplink"):
        separate_downlink_doppler([1, 2], [8e9, 32e9], np.eye(2), uplinks_hz=[7e9, 34e9])
    for pair in ([8e9, 8e9 + 0.1], [0, 1], [np.inf, 1], [1]):
        with pytest.raises(ValueError, match="frequencies"):
            separate_downlink_doppler([1, 2], pair, np.eye(2), uplinks_hz=None)
    with pytest.raises(ValueError, match="residuals"):
        separate_downlink_doppler([np.nan, 2], [8e9, 32e9], np.eye(2), uplinks_hz=None)
    with pytest.raises(ValueError, match="Doppler covariance"):
        separate_downlink_doppler([1, 2], [8e9, 32e9], [[1, 2], [2, 1]], uplinks_hz=None)

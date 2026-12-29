import numpy as np
import pytest

from sim.estimation.deep_space_tracking import (
    CorrectionLedger,
    CorrectionTerm,
    DeepSpaceOccultor,
    DsnRangeUnitCalibration,
    LegDelayCorrection,
    ShapiroBody,
    endpoint_from_callable,
    integrate_deep_space_doppler,
    predict_camera_bearing,
    predict_deep_space_observation,
    predict_deep_space_range,
    predict_optical_observation,
    predict_sequential_range,
    predict_surface_topocentric,
    sample_ephemeris_state,
    shapiro_delay_s,
    with_phase_center,
)


def endpoint(name, position, velocity=0.0, *, origin="SSB", partials_at=None, coverage=(-5000.0, 6000.0)):
    return endpoint_from_callable(
        name,
        lambda t, position=position, velocity=velocity: np.array(
            [position + velocity * t, 0.0, 0.0, velocity, 0.0, 0.0]
        ),
        coverage_s=coverage,
        origin=origin,
        partials_at=partials_at,
    )


def test_complete_correction_ledger_rejects_ambiguous_status_and_tracks_delays():
    ledger = CorrectionLedger.from_mapping(
        {
            "clock": {"status": "applied", "delay_s": -0.25, "source": "clock-fit"},
            "transponder": {"status": "applied", "delay_s": 0.4},
            "propagation": {"status": "applied", "delay_s": 0.002},
            "relativistic": "excluded",
            "plasma": "preapplied",
        }
    )
    assert ledger.clock_offset_s == -0.25
    assert ledger.transponder_delay_s == 0.4
    assert ledger.path_delay_s == 0.002
    with pytest.raises(ValueError, match="ambiguous"):
        CorrectionLedger.from_mapping({"clock": "excluded"})
    duplicate = {
        "clock": "excluded",
        "CLOCK": "excluded",
        "transponder": "excluded",
        "propagation": "excluded",
        "relativistic": "excluded",
        "plasma": "excluded",
    }
    with pytest.raises(ValueError, match="exactly once"):
        CorrectionLedger.from_mapping(duplicate)
    with pytest.raises(ValueError, match="exactly once"):
        CorrectionLedger((CorrectionTerm("clock", "excluded"),) * 5)


def test_three_endpoint_path_has_real_relay_events_and_implicit_partials():
    probe = endpoint(
        "probe",
        2.0e8,
        -20.0,
        partials_at=lambda t: np.array([[1.0], [0.0], [0.0]]),
    )
    tx = endpoint("tx", 0.0, 10.0)
    rx = endpoint("rx", 100.0, -5.0)
    result = predict_deep_space_observation(
        [tx, probe, rx],
        2000.0,
        turnaround_s=0.4,
        corrections=CorrectionLedger.none(),
        parameters=("probe_x",),
    )
    light = 299792.458
    t2 = (light * 2000.0 - 2.0e8 + 100.0 - 5.0 * 2000.0) / (light - 20.0)
    t1 = ((light + 20.0) * (t2 - 0.4) - 2.0e8) / (light - 10.0)
    assert result.path.legs[1].transmit_s == pytest.approx(t2, abs=1.0e-10)
    assert result.path.legs[0].transmit_s == pytest.approx(t1, abs=1.0e-10)
    assert result.path.event_times_s == pytest.approx((t1, t2 - 0.4, t2, 2000.0), abs=1.0e-10)
    assert result.path.turnaround_s == pytest.approx(0.4)
    rate = predict_deep_space_observation([tx, probe, rx], 2000.0, kind="range_rate", turnaround_s=0.4)
    h = 0.1
    numeric_rate = (
        predict_deep_space_observation([tx, probe, rx], 2000.0 + h, turnaround_s=0.4).range_km
        - predict_deep_space_observation([tx, probe, rx], 2000.0 - h, turnaround_s=0.4).range_km
    ) / (2.0 * h)
    assert rate.value == pytest.approx(numeric_rate, abs=1.0e-6)
    assert result.path.partials_km["probe_x"] == pytest.approx(
        (
            predict_deep_space_observation(
                [tx, endpoint("probe", 2.0e8 + 1.0, -20.0), rx],
                2000.0,
                turnaround_s=0.4,
            ).range_km
            - predict_deep_space_observation(
                [tx, endpoint("probe", 2.0e8 - 1.0, -20.0), rx],
                2000.0,
                turnaround_s=0.4,
            ).range_km
        )
        / 2.0,
        abs=1.0e-6,
    )


def test_applied_clock_path_and_transponder_delays_move_physical_events():
    tx = endpoint("tx", 0.0)
    relay = endpoint("relay", 100000.0)
    rx = endpoint("rx", 200000.0)
    baseline = predict_deep_space_range([tx, relay, rx], 1000.0)
    corrected = predict_deep_space_range(
        [tx, relay, rx],
        1000.0,
        turnaround_s=0.25,
        corrections={
            "clock": {"status": "applied", "delay_s": 0.5},
            "transponder": {"status": "applied", "delay_s": 0.1},
            "propagation": {"status": "applied", "delay_s": 0.02},
            "relativistic": "excluded",
            "plasma": "preapplied",
        },
    )
    assert corrected.path.receive_s == pytest.approx(1000.5)
    assert corrected.path.total_delay_s == pytest.approx(0.25 + 0.1 + 0.04)
    assert corrected.path.legs[-1].transmit_s > baseline.path.legs[-1].transmit_s


def test_available_epoch_is_checked_after_applied_receive_clock_correction():
    tx = endpoint("tx", 0.0)
    rx = endpoint("rx", 1000.0)
    corrections = {
        "clock": {"status": "applied", "delay_s": 0.5},
        "transponder": "excluded",
        "propagation": "excluded",
        "relativistic": "excluded",
        "plasma": "excluded",
    }
    with pytest.raises(ValueError, match="physical receive epoch"):
        predict_deep_space_range([tx, rx], 10.0, available_s=10.25, corrections=corrections)
    result = predict_deep_space_range([tx, rx], 10.0, available_s=10.5, corrections=corrections)
    assert result.path.receive_s == pytest.approx(10.5)
    assert result.path.available_s == pytest.approx(10.5)


def test_coverage_frame_and_occultation_are_checked_at_signal_events():
    tx = endpoint("tx", -1000.0, coverage=(-2.0, 2.0))
    rx = endpoint("rx", 1000.0, coverage=(-2.0, 2.0))
    body = endpoint("body", 0.0, coverage=(-2.0, 2.0))
    with pytest.raises(ValueError, match="Occulted"):
        predict_deep_space_observation(
            [tx, rx],
            0.01,
            occultors=(DeepSpaceOccultor(body, 20.0),),
        )
    with pytest.raises(ValueError, match="coverage"):
        predict_deep_space_observation([endpoint("tx", 0.0, coverage=(1.0, 2.0)), rx], 0.01)
    with pytest.raises(ValueError, match="frames"):
        predict_deep_space_observation(
            [tx, endpoint_from_callable("rx2", lambda t: rx.at(t), coverage_s=(-2, 2), frame="Mars/J2000/TDB")],
            0.01,
        )
    with pytest.raises(ValueError, match="time scale"):
        endpoint_from_callable("bad-scale", lambda t: np.zeros(6), coverage_s=(-2, 2), frame="SSB/J2000/TT")
    with pytest.raises(ValueError, match="coverage"):
        endpoint_from_callable("bad-coverage", lambda t: np.zeros(6), coverage_s=())


def test_count_changes_are_phase_continuous_and_require_full_coverage():
    tx = endpoint("tx", 0.0)
    rx = endpoint("rx", 299792.458)
    integrated = integrate_deep_space_doppler(
        [tx, rx],
        0.0,
        10.0,
        frequency_segments=((-5.0, 5.0, 1000.0), (5.0, 20.0, 2000.0)),
    )
    assert integrated.value_hz == pytest.approx(500.0)
    assert integrated.first.path.legs[0].transmit_s == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="count coverage"):
        integrate_deep_space_doppler([tx, rx], 0.0, 10.0, frequency_segments=((1.0, 10.0, 1000.0),))


def test_linear_frequency_ramp_integrates_phase_without_a_reset():
    tx = endpoint("tx", 0.0)
    rx = endpoint("rx", 299792.458)
    integrated = integrate_deep_space_doppler([tx, rx], 0.0, 10.0, frequency_segments=((0.0, 10.0, 1000.0, 10.0),))
    assert integrated.cycles_difference == pytest.approx(500.0)
    assert integrated.value_hz == pytest.approx(50.0)
    with pytest.raises(ValueError, match="Invalid Doppler frequency"):
        integrate_deep_space_doppler([tx, rx], 0.0, 10.0, frequency_segments=((0.0, 10.0, 100.0, -20.0),))
    with pytest.raises(ValueError, match="positive frequency_hz"):
        predict_deep_space_observation([tx, rx], 0.0, kind="doppler", frequency_hz=True)
    physical = integrate_deep_space_doppler(
        [tx, rx],
        0.0,
        10.0,
        frequency_segments=((-1.0, 9.0, 1000.0, 10.0),),
        frequency_epoch="transmit",
    )
    assert physical.cycles_difference == pytest.approx(500.0)
    with pytest.raises(ValueError, match="frequency_epoch"):
        integrate_deep_space_doppler(
            [tx, rx], 0.0, 1.0, frequency_segments=((0.0, 1.0, 1000.0),), frequency_epoch="utc"
        )


def test_receive_tagged_ramp_weights_light_time_change_by_interval_frequency():
    speed = 100.0
    carrier_hz = 1.0e6
    ramp_hz_s = 500.0
    duration_s = 10.0
    tx = endpoint("tx", 300000.0, speed, coverage=(-10.0, 20.0))
    rx = endpoint("rx", 0.0, coverage=(-10.0, 20.0))
    result = integrate_deep_space_doppler(
        [tx, rx],
        0.0,
        duration_s,
        frequency_segments=((0.0, duration_s, carrier_hz, ramp_hz_s),),
        frequency_epoch="receive",
    )
    # For x_tx(u)=x0+v*u, the retarded transmit interval is C/(C+v)
    # times the receive interval.  Integrating the receive-tagged ramp over
    # that interval gives the exact coherent count for this linear case.
    expected = (
        (carrier_hz * duration_s + 0.5 * ramp_hz_s * duration_s**2)
        * 299792.458
        / (299792.458 + speed)
        - carrier_hz * duration_s
    )
    assert result.cycles_difference == pytest.approx(expected, abs=1.0e-7)


def test_compensated_transmit_ramp_preserves_excess_at_large_epoch():
    tx = endpoint("tx", 0.0, coverage=(-2.0e15, 2.0e15))
    rx = endpoint("rx", 299792.458, coverage=(-2.0e15, 2.0e15))
    start = 1.0e15
    stop = start + 10.0
    rate = 123.456789
    integrated = integrate_deep_space_doppler(
        [tx, rx],
        start,
        stop,
        frequency_segments=((start - 1.0, stop - 1.0, 8.4e9, rate),),
        frequency_epoch="transmit",
    )
    # The carrier-sized integral and nominal count are both about 8.4e10
    # cycles.  The observable is only the 0.5*rate*T^2 excess.
    assert integrated.cycles_difference == pytest.approx(0.5 * rate * 100.0, abs=1.0e-8)
    assert integrated.value_hz == pytest.approx(0.5 * rate * 10.0, abs=1.0e-9)


def test_sample_ephemeris_state_restores_sub_ulp_local_offset_with_velocity():
    origin = 1.0e16
    epochs = []

    def state_at(epoch):
        epochs.append(epoch)
        elapsed = epoch - origin
        return np.array([elapsed, 2.0 * elapsed, -elapsed, 1.0, 2.0, -1.0])

    sampled = sample_ephemeris_state(state_at, origin, 1.0)

    # The absolute epoch cannot represent origin + 1 s, but the local state
    # remains recoverable from the provider's first-order velocity.
    assert epochs == [origin]
    assert sampled == pytest.approx([1.0, 2.0, -1.0, 1.0, 2.0, -1.0])


def test_sample_ephemeris_state_validates_provider_and_inputs():
    with pytest.raises(ValueError, match="callable"):
        sample_ephemeris_state(None, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite elapsed"):
        sample_ephemeris_state(lambda _epoch: np.zeros(6), np.inf, 0.0)
    with pytest.raises(ValueError, match="six-state"):
        sample_ephemeris_state(lambda _epoch: np.zeros(3), 0.0, 0.0)
    with pytest.raises(ValueError, match="six-state"):
        sample_ephemeris_state(lambda _epoch: np.full(6, np.nan), 0.0, 0.0)


def test_sample_ephemeris_state_leaves_representable_epoch_unchanged():
    origin = 1.0e16
    offset = 4.0

    def state_at(epoch):
        elapsed = epoch - origin
        return np.array([elapsed, 0.0, 0.0, 2.0, 0.0, 0.0])

    assert sample_ephemeris_state(state_at, origin, offset) == pytest.approx([4.0, 0.0, 0.0, 2.0, 0.0, 0.0])


def test_signed_dynamic_media_callback_is_solved_and_recorded():
    tx = endpoint("tx", 0.0)
    rx = endpoint("rx", 299792.458)
    calls = []

    def callback(transmitter, receiver, transmit_s, receive_s, transmitter_state, receiver_state):
        calls.append((transmitter, receiver, transmit_s, receive_s, transmitter_state.copy(), receiver_state.copy()))
        return -0.1

    baseline = predict_deep_space_range([tx, rx], 10.0)
    corrected = predict_deep_space_range(
        [tx, rx],
        10.0,
        leg_delay_correction=LegDelayCorrection("phase-advance", callback, source="media-fit-v2"),
    )
    assert corrected.path.legs[0].transmit_s == pytest.approx(baseline.path.legs[0].transmit_s + 0.1)
    assert corrected.path.total_delay_s == pytest.approx(-0.1)
    assert corrected.path.dynamic_delay == {"name": "phase-advance", "source": "media-fit-v2"}
    assert calls and calls[0][0:2] == ("tx", "rx")
    assert calls[0][4].shape == (6,) and calls[0][5].shape == (6,)
    with pytest.raises(ValueError, match="non-positive"):
        predict_deep_space_range(
            [tx, rx],
            10.0,
            leg_delay_correction=LegDelayCorrection("invalid", lambda *_: -2.0),
        )


def test_dsn_range_units_wrap_resolve_and_scale_partials_with_source_receipt():
    tx = endpoint("tx", 0.0)
    rx = endpoint(
        "rx",
        449.688687,
        partials_at=lambda _t: np.array([[1.0], [0.0], [0.0]]),
    )
    ambiguous = predict_sequential_range(
        [tx, rx],
        10.0,
        parameters=("rx_x",),
        dsn_calibration=DsnRangeUnitCalibration(
            1.0e-3,
            range_modulus_ru=1,
            source="DSN sequential-range calibration record",
            band="X",
            uplink_frequency_hz=7.2e9,
        ),
    )
    assert ambiguous.units == "RU"
    assert ambiguous.value == pytest.approx(0.5, abs=1.0e-10)
    assert ambiguous.metadata["ambiguity_status"] == "ambiguous"
    assert ambiguous.metadata["calibration_source"] == "DSN sequential-range calibration record"
    assert ambiguous.metadata["raw_range_ru"] == pytest.approx(1.5, abs=1.0e-10)
    assert ambiguous.partials["rx_x"] == pytest.approx(1.0 / 299.792458, rel=1.0e-12)

    resolved = predict_sequential_range(
        [tx, rx],
        10.0,
        dsn_calibration=DsnRangeUnitCalibration(
            1.0e-3,
            range_modulus_ru=1,
            ambiguity_count=3,
            source="DSN sequential-range calibration record",
        ),
    )
    assert resolved.value == pytest.approx(3.5, abs=1.0e-10)
    assert resolved.metadata["ambiguity_status"] == "resolved"
    unambiguous = predict_sequential_range(
        [tx, rx],
        10.0,
        dsn_calibration=DsnRangeUnitCalibration(1.0e-3, range_modulus_ru=0, source="DSN no-modulo record"),
    )
    assert unambiguous.value == pytest.approx(1.5, abs=1.0e-10)
    assert unambiguous.metadata["ambiguity_status"] == "unambiguous"
    with pytest.raises(ValueError, match="requires range_modulus_ru"):
        DsnRangeUnitCalibration(1.0e-3, ambiguity_count=1)


def test_shapiro_delay_and_phase_center_corrections_are_explicit():
    emitter = np.array([1.0e8, 0.0, 0.0])
    receiver = np.array([2.0e8, 0.0, 0.0])
    center = np.zeros(3)
    delay = shapiro_delay_s(emitter, receiver, center, mu_km3_s2=398600.4355)
    expected = 2.0 * 398600.4355 / 299792.458**3 * np.log(2.0)
    assert delay == pytest.approx(expected)
    body = endpoint_from_callable("Earth", lambda _t: np.zeros(6), coverage_s=(-5000.0, 6000.0), origin="Earth")
    tx = endpoint("tx", 1.0e8)
    rx = endpoint("rx", 2.0e8)
    applied = CorrectionLedger.from_mapping(
        {
            "clock": "excluded",
            "transponder": "excluded",
            "propagation": "excluded",
            "relativistic": {"status": "applied", "source": "earth-monopole"},
            "plasma": "excluded",
        }
    )
    observation = predict_deep_space_range(
        [tx, rx], 1000.0, corrections=applied, shapiro_bodies=(ShapiroBody("Earth", 398600.4355, body),)
    )
    assert observation.path.total_delay_s == pytest.approx(delay, rel=2e-12)
    with pytest.raises(ValueError, match="applied relativistic"):
        predict_deep_space_range([tx, rx], 1000.0, shapiro_bodies=(ShapiroBody("Earth", 398600.4355, body),))
    with pytest.raises(ValueError, match="singular"):
        shapiro_delay_s([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], mu_km3_s2=398600.4355)

    shifted = with_phase_center(tx, [1.0, 0.0, 0.0], source="HGA phase center")
    assert shifted.at(0.0)[:3] == pytest.approx(np.array([1.0e8 + 1.0, 0.0, 0.0]))
    result = predict_sequential_range([shifted, rx], 1000.0, code_delay_s=1.0e-3, range_bias_km=2.0)
    assert result.kind == "sequential_range"
    assert result.value == pytest.approx(1.0e8 - 1.0 + 299.792458 + 2.0)
    assert result.metadata["code_delay_s"] == pytest.approx(1.0e-3)
    with pytest.raises(ValueError, match="path_scale"):
        predict_sequential_range([tx, rx], 1000.0, path_scale=True)


def test_body_frame_phase_center_requires_attitude_and_applies_rotation_rate():
    tx = endpoint("tx", 0.0)
    with pytest.raises(ValueError, match="rotation_at"):
        with_phase_center(tx, [1.0, 0.0, 0.0], frame="body")
    body = with_phase_center(
        tx,
        [1.0, 0.0, 0.0],
        frame="body",
        rotation_at=lambda _t: (np.eye(3), np.diag([0.1, 0.2, 0.3])),
    )
    assert body.at(0.0)[:3] == pytest.approx([1.0, 0.0, 0.0])
    assert body.at(0.0)[3:] == pytest.approx([0.1, 0.0, 0.0])


def test_optical_astrometric_apparent_surface_and_camera_outputs_are_distinct():
    target = endpoint_from_callable(
        "Mars",
        lambda t: np.array([1.0e8, 1.0e5, 0.0, 0.0, 0.0, 0.0]),
        coverage_s=(-5000.0, 6000.0),
        origin="Mars",
    )
    observer = endpoint("Earth", 0.0, 30.0, origin="Earth")
    astrometric = predict_optical_observation([target, observer], 100.0, representation="astrometric")
    apparent = predict_optical_observation([target, observer], 100.0, representation="apparent")
    assert astrometric.frame_representation == "astrometric"
    assert apparent.frame_representation == "apparent"
    assert not np.allclose(astrometric.direction, apparent.direction)

    def basis(t):
        return np.eye(3)

    topocentric = predict_surface_topocentric([target, observer], 100.0, basis_at=basis)
    camera = predict_camera_bearing([target, observer], 100.0, camera_rotation_at=basis)
    assert topocentric.kind == "surface_topocentric"
    assert camera.kind == "camera_bearing"
    assert topocentric.frame_representation != camera.frame_representation


@pytest.mark.parametrize("frequency_epoch", ["receive", "transmit"])
def test_sub_ulp_change_in_media_is_retained_in_doppler_count(frequency_epoch):
    start = 1.0e9
    coverage = (start - 5.0, start + 15.0)
    tx = endpoint("tx", 0.0, coverage=coverage)
    rx = endpoint("rx", 299792.458, coverage=coverage)

    def delay(_tx, _rx, _t, receive, *_states):
        return (receive - start) * 1.0e-10

    count = integrate_deep_space_doppler(
        [tx, rx],
        start,
        start + 10.0,
        frequency_segments=((start - 2.0, start + 11.0, 8.4e9),),
        frequency_epoch=frequency_epoch,
        leg_delay_correction=LegDelayCorrection("wet", delay, source="synthetic"),
    )
    # Ten seconds add 1 ns of propagation time, or 8.4 fewer cycles.
    assert count.cycles_difference == pytest.approx(-8.4, abs=1.0e-10)


def test_distinct_station_clocks_map_count_and_ramp_epochs():
    from sim.estimation import StationClockPair

    endpoints = [endpoint("tx", 0), endpoint("craft", 299792.458), endpoint("rx", 0)]
    clocks = StationClockPair(lambda t: 0.5 + t * 1e-6, lambda t: 0.2 - t * 2e-6, "synthetic A/B")
    ledger = CorrectionLedger.none().to_dict()
    ledger["clock"] = {"status": "applied", "source": clocks.source}
    inputs = dict(
        frequency_segments=((-5.0, 15.0, 1e6, 2.0),),
        frequency_epoch="transmit",
        station_clocks=clocks,
        corrections=ledger,
    )
    result = integrate_deep_space_doppler(endpoints, 0.0, 10.0, **inputs)
    # Two one-second legs. First transform receive tags into coordinate
    # time, then subtract propagation and transform to transmitter time.
    u = (0.5 - 2) * (1.0 + 2e-6) - 0.2
    v = (10.5 + 1e-5 - 2) * (1.0 + 2e-6) - 0.2
    expected = 1e6 * (v - u - 10.0) + (v + 5.0) ** 2 - (u + 5.0) ** 2
    assert result.cycles_difference == pytest.approx(expected, abs=1e-8)
    assert result.first.path.legs[-1].receive_s == 0.5
    assert result.count_start_s == 0.0
    assert result.station_clock_receipt["source"] == "synthetic A/B"
    assert result.station_clock_receipt["coordinate_minus_transmitter_s"][0] == pytest.approx(0.200003)
    with pytest.raises(ValueError, match="applied clock"):
        integrate_deep_space_doppler(endpoints, 0.0, 10.0, **{**inputs, "corrections": None})
    ledger["clock"]["delay_s"] = 0.25
    with pytest.raises(ValueError, match="zero static offset"):
        integrate_deep_space_doppler(endpoints, 0.0, 10.0, **inputs)
    with pytest.raises(ValueError, match="transmit frequency"):
        integrate_deep_space_doppler(endpoints, 0.0, 10.0, **{**inputs, "frequency_epoch": "receive"})


def test_ramped_count_geometric_derivative_at_moving_transmit_epochs():
    def run(speed, solve=False):
        relay = endpoint("spacecraft", 500000.0, speed, partials_at=lambda t: np.array([[t], [0], [0]]))
        return integrate_deep_space_doppler(
            [endpoint("uplink", 0.0), relay, endpoint("downlink", 100.0)],
            0.0,
            60.0,
            frequency_segments=[(-100.0, 20.0, 7e9, 250.0), (20.0, 100.0, 7e9 + 30000.0, -350.0)],
            ratio=880 / 749,
            nominal_frequency_hz=8.4e9,
            frequency_epoch="transmit",
            parameters=("speed",) if solve else (),
        )

    h = 1.0e-3
    fd = (run(2.0 + h).value_hz - run(2.0 - h).value_hz) / (2 * h)
    assert run(2.0, True).geometric_partials_hz == pytest.approx([fd], rel=1.0e-7)


@pytest.mark.parametrize("offset", [-9e-13, 9e-13])
@pytest.mark.parametrize("frequency_epoch", ["receive", "transmit"])
def test_count_rejects_sub_picosecond_ramp_gaps_and_overlaps(offset, frequency_epoch):
    path = [endpoint("tx", 0.0), endpoint("rx", 299792.458)]
    with pytest.raises(ValueError, match="contiguous"):
        integrate_deep_space_doppler(
            path,
            0.0,
            2.0,
            frequency_segments=((-2.0, 0.5, 8.4e9), (0.5 + offset, 3.0, 8.4e9)),
            frequency_epoch=frequency_epoch,
        )

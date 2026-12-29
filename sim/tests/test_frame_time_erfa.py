"""Offline comparisons with ERFA and published Earth orientation samples."""

from datetime import date, datetime, timedelta

import erfa
import numpy as np
import pytest

from sim.frame_time import (
    EarthOrientation,
    EopError,
    EopRecord,
    EopSeries,
    FrameTransformContext,
    TimeScale,
    format_epoch,
    parse_epoch,
    state_transform_matrix,
    tai_minus_utc,
)


@pytest.mark.parametrize(
    "dut1",
    [
        (-0.4077601, 0.5912821, 0.5901752),  # Bulletin A
        (-0.4077600, 0.5912975, 0.5902149),  # Bulletin B
    ],
)
def test_sampled_ut1_replays_first_midnight_after_leap(dut1):
    # https://maia.usno.navy.mil/ser7/finals2000A.all, MJD 57753–57755.
    # Use just UT1-UTC, with zero polar motion for this time-only test.
    series = EopSeries(
        tuple(EopRecord(day, 0.0, 0.0, value) for day, value in enumerate(dut1, 57753)),
        "test", "USNO 2016 leap boundary", "0" * 64,
    )
    utc = erfa.dtf2d("UTC", 2017, 1, 1, 0, 0, 0.0)
    ut1 = erfa.utcut1(*utc, dut1[1])
    _, _, _, clock = erfa.d2dtf("UT1", 6, *ut1)
    label = f"2017-01-01T00:00:00.{clock['f']:06d}"
    midnight = parse_epoch("2017-01-01T00:00:00", "UTC")
    assert format_epoch(midnight, "UT1", dut1_s=series.sample(midnight).dut1_s) == label
    replay = series.resolve_ut1(label)
    assert replay.source_scale is TimeScale.UT1
    assert replay.tai_seconds == midnight.tai_seconds
    # The previous microsecond still lands inside the unsupported UTC leap.
    with pytest.raises(EopError, match="leap second"):
        series.resolve_ut1(f"2017-01-01T00:00:00.{clock['f'] - 1:06d}")


def test_all_positive_leaps_match_erfa_to_the_last_microsecond():
    # ERFA's own table determines the event days independently of OEL's JSON.
    transitions = [
        (date(year, month, 1), offset)
        for year, month, offset in erfa.leap_seconds.get()
        if (1972, 1) < (year, month) <= (2026, 12)
    ]
    assert len(transitions) == 27
    for midnight, offset in transitions:
        day = midnight - timedelta(days=1)
        label = f"{day}T23:59:60.999999"
        epoch = parse_epoch(label, "UTC")
        assert tai_minus_utc(epoch) == offset - 1
        assert tai_minus_utc(parse_epoch(f"{midnight}T00:00:00", "UTC")) == offset
        utc = erfa.dtf2d("UTC", day.year, day.month, day.day, 23, 59, 60.999999)
        tai = erfa.utctai(*utc)
        for scale, jd in (("TAI", tai), ("TT", erfa.taitt(*tai))):
            year, month, dom, clock = erfa.d2dtf(scale, 6, *jd)
            h, m, s, us = clock
            expected = f"{date(year, month, dom)}T{h:02d}:{m:02d}:{s:02d}.{us:06d}"
            assert format_epoch(epoch, scale) == expected
            assert format_epoch(parse_epoch(expected, scale), "UTC") == label


def test_sofa_earth_attitude_worked_example_with_pole_corrections():
    # SOFA Tools for Earth Attitude, C issue 18, §§5.1, 5.2 and 5.5
    # https://www.iausofa.org/s/sofa_pn_c.pdf
    # These are the cookbook's illustrative EOP and final matrices.
    eop = EarthOrientation(
        dut1_s=-0.072073685, xp_arcsec=0.0349282, yp_arcsec=0.4833163,
        ddpsi_rad=-55.0655 * erfa.DMAS2R, ddeps_rad=-6.3580 * erfa.DMAS2R,
        dx_mas=0.1750, dy_mas=-0.2259, source="SOFA Earth Attitude example",
    )
    context = FrameTransformContext(parse_epoch("2007-04-05T12:00:00", "UTC"), eop)
    legacy = [
        [0.973104317712772, 0.230363826174782, -0.000703163477127],
        [-0.230363800391868, 0.973104570648022, 0.000118545116892],
        [0.000711560100206, 0.000046626645796, 0.999999745754058],
    ]
    modern = [
        [0.973104317697535, 0.230363826239128, -0.000703163482198],
        [-0.230363800456037, 0.973104570632801, 0.000118545366625],
        [0.000711560162668, 0.000046626403995, 0.999999745754024],
    ]
    # OEL includes the TIO locator s' (~17 prad here) absent from §5.2.
    # OEL also recomputes the CIO locator s after applying dX,dY in §5.5.
    for frame, reference, tolerance in (("EME2000", legacy, 2e-11), ("GCRF", modern, 1e-12)):
        rotation = state_transform_matrix(frame, "ITRF", context=context)[:3, :3]
        np.testing.assert_allclose(rotation, reference, atol=tolerance, rtol=0)


@pytest.mark.parametrize(
    ("label", "dut1"),
    [
        ("1972-01-01T00:00:00", -0.125),
        ("1972-06-30T23:59:59.999999", -0.4),
        ("1972-07-01T00:00:00", 0.6),
        ("1997-02-26T23:59:58", 0.125),
        ("1997-02-27T00:00:02", 0.125),
        ("2000-01-01T12:00:00", 0.355),
        ("2016-12-31T23:59:59.125", -0.4),
        ("2017-01-01T00:00:00", 0.6),
        ("2026-12-31T23:59:59.999999", -0.125),
    ],
)
def test_state_transforms_against_erfa_across_utc_coverage(label, dut1):
    # Fixed synthetic polar motion. ERFA independently evaluates OEL's
    # legacy formulas. For GCRF the two paths share ERFA primitives and
    # this checks OEL's time handling, assembly and velocity coupling.
    eop = EarthOrientation(dut1, -0.128, 0.370, source="synthetic")
    context = FrameTransformContext(parse_epoch(label, "UTC"), eop)
    xp, yp = eop.xp_arcsec * erfa.DAS2R, eop.yp_arcsec * erfa.DAS2R
    dt = datetime.fromisoformat(label)
    utc = erfa.dtf2d("UTC", dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
    tt = erfa.taitt(*erfa.utctai(*utc))
    ut1 = erfa.utcut1(*utc, dut1)

    def geometric_eqeq(t):
        return erfa.nut80(*t)[0] * np.cos(erfa.obl80(*t))

    # TEME uses the geometric equation of the equinoxes and a block
    # rotation of both vectors under the Vallado contract.
    teme = erfa.rz(geometric_eqeq(tt), erfa.pnm80(*tt))
    expected = np.kron(np.eye(2), teme)
    actual = state_transform_matrix("EME2000", "TEME", context=context)
    np.testing.assert_allclose(actual, expected, atol=5e-14, rtol=0)

    def rotation(frame, offset_s):
        t = (tt[0], tt[1] + offset_s / erfa.DAYSEC)
        u = (ut1[0], ut1[1] + offset_s / erfa.DAYSEC)
        if frame == "GCRF":
            return erfa.c2t06a(*t, *u, xp, yp)
        # All three evaluations stay on one side of the IERS 1996 change.
        eqeq = erfa.eqeq94(*t) if dt >= datetime(1997, 2, 27) else geometric_eqeq(t)
        polar = erfa.pom00(xp, yp, erfa.sp00(*t))
        return erfa.c2teqx(erfa.pnm80(*t), erfa.gmst82(*u) + eqeq, polar)

    # Legacy scalar UTC JD loses up to ~20 us vs split JD. In GCRF the
    # float TAI clock loses up to 0.12 us and the 10 s centered derivative
    # has a leading Earth-spin error of omega**3 * 10**2 / 6 (~6.5e-12/s).
    for frame, angle_tol, rate_tol in (("EME2000", 2e-9, 5e-13), ("GCRF", 1.1e-11, 7e-12)):
        r = rotation(frame, 0)
        rate = (rotation(frame, 1) - rotation(frame, -1)) / 2
        jac = state_transform_matrix(frame, "ITRF", context=context)
        np.testing.assert_allclose(jac[:3, :3], r, atol=angle_tol, rtol=0)
        np.testing.assert_array_equal(jac[:3, 3:], np.zeros((3, 3)))
        np.testing.assert_allclose(jac[3:, :3], rate, atol=rate_tol, rtol=0)
        np.testing.assert_allclose(jac[3:, 3:], r, atol=angle_tol, rtol=0)

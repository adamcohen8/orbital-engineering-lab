"""Independent timing, phase, import and dynamic tracking controls."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from sim.estimation.measurement_evidence import verify_observation
from sim.estimation.radiometric import C, predict_radio
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import (
    replay_continuous_tracking_od,
    run_continuous_tracking_od,
    validate_problem,
    verify_sources,
)
from sim.pro_tracking_od.radio_inputs import radio_tdm_rows

demo = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/radio_pass.py"))
observation = demo["observation"]


def site(name, x, v=0.0, clock=0.0):
    return dict(
        id=name, frame="inertial", position_km=[x, 0.0, 0.0], velocity_km_s=[v, 0.0, 0.0], clock_correction_s=clock
    )


def test_one_way_and_round_trip_clock_delays_and_units():
    r = site("R", 100.0, clock=3e-6)

    def fixed(t):
        return np.array([3000.0, 0.0, 0.0])

    one = observation(0, r)
    observed, events = predict_radio(one, fixed)
    assert observed == pytest.approx(2900 + C * (4e-8 - 4e-6), abs=1e-10)
    assert events["end"]["legs"]["downlink"]["receive_s"] == 3e-6
    for tx in (r, site("T", -200.0, clock=-3e-6)):
        row = observation(1.0, r, tx)
        expected = (2900 + 3000 - tx["position_km"][0]) / C + 2e-6 + 8e-8 + tx["clock_correction_s"] - 3e-6
        for scale in (1.0, 0.5):
            row["path_scale"] = scale
            for unit, factor in (("s", 1.0), ("km", C)):
                row["units"] = [unit]
                actual, e = predict_radio(row, fixed)
                legs = e["end"]["legs"]
                assert legs["downlink"]["transmit_s"] - legs["uplink"]["receive_s"] == pytest.approx(2e-6, abs=1e-14)
                assert actual == pytest.approx(expected * factor * scale, abs=1e-11)
    count = observation(30, r, r, count=True)
    count["signal"]["ramps"][0]["rate_hz_s"] = 0.0
    assert predict_radio(count, fixed)[0] == pytest.approx(0.0, abs=1e-8)


def test_constant_velocity_analytic_fractional_count():
    rx = site("R", 0.0)
    row = observation(30.0, rx, rx, count=True)
    row["signal"]["ramps"][0]["rate_hz_s"] = 0.0
    v = 6.1

    def orbit(t):
        return np.array([2000 + v * t, 0.0, 0.0])

    rate = -row["reference_frequency_hz"] * 2 * v / (C + v)
    assert predict_radio(row, orbit)[0] == pytest.approx(rate, abs=1e-6)
    row["units"] = ["cycles"]
    row["signal"]["sign"] = "reference_minus_received"
    result, events = predict_radio(row, orbit)
    assert result == pytest.approx(-20 * rate, abs=1e-5)
    assert abs(result - round(result)) > 0.01
    assert events["count"]["average_hz"] == pytest.approx(-rate, abs=1e-6)


def independent_count():
    """Closed-form 1D retarded times and midpoint integration of frequency.

    A known impulse, a ramp discontinuity and a delayed coherent turnaround
    each split the integral at their own receive epochs.
    """
    vr, vt = 0.3, -0.2
    rx = site("R", 100.0, vr, 2.0e-6)
    tx = site("T", -150.0, vt, -4.0e-6)
    row = observation(90.0, rx, tx, count=True)
    t0, t1 = 70.0 + 2e-6, 90.0 + 2e-6
    burn = 76.0
    ratio = 240 / 221
    a = 0.008
    dv = 0.002

    def times(r):
        # Solve (C + v)t + 0.5 a t² = (C + vr)r - C d + rx0 - x0.
        rhs = (C + vr) * r - C * 4e-8 + 100.0 - 3000.0
        after = rhs > (C + 4) * burn + 0.5 * a * burn**2
        k = C + 4 + dv * after
        y = rhs + dv * burn * after
        down = 2 * y / (k + np.sqrt(k * k + 2 * a * y))
        up = down - 2e-6
        x = 3000 + 4 * up + 0.5 * a * up**2 + dv * np.maximum(up - burn, 0.0)
        emit = (C * (up - 4e-8) - x - 150.0) / (C - vt)
        slope = (C + vr) / (C + 4 + a * down + dv * (down > burn)) * (C - 4 - a * up - dv * (up > burn)) / (C - vt)
        return down, up, emit + 4e-6, slope

    cuts = sorted(
        [
            t0,
            t1,
            *[
                brentq(lambda t, i=i, event=event: times(t)[i] - event, t0, t1)
                for i, event in enumerate([burn, burn, 82.0])
            ],
        ]
    )

    def integrate(n):
        total = 0.0
        for left, right in zip(cuts, cuts[1:]):
            mid = left + (np.arange(n) + 0.5) * (right - left) / n
            _, _, emit, slope = times(mid)
            frequency = 2.1e9 + np.where(emit < 82, 2 * (emit + 60), 500.0)
            total += (right - left) * np.mean(ratio * (frequency * slope - 2.1e9))
        return total / 20.0

    def motion(t):
        return np.array([3000.0 + 4 * t + 0.5 * a * t * t + dv * max(t - burn, 0.0), 0.0, 0.0])

    expected = integrate(65536)
    value, events = predict_radio(row, motion)
    return value, expected, integrate(32768), events


def test_accelerated_three_way_ramped_frequency_against_quadrature():
    actual, expected, coarse, events = independent_count()
    assert len(events["count"]["ramp_intervals"]) == 2
    assert abs(coarse - expected) < 1.0e-6
    assert abs(actual - expected) < 0.001


@pytest.mark.parametrize(
    "fault", ["gap", "missing", "late", "end", "bad_ratio", "delay", "ambiguous", "sign", "units", "path"]
)
def test_unsupported_or_ambiguous_radio_input(fault):
    r = site("R", 0.0)
    row = observation(90.0, r, r, count=True)
    ramps = row["signal"]["ramps"]
    if fault == "gap":
        ramps[1]["start_s"] += 0.001
    if fault == "missing":
        ramps.clear()
    if fault == "late":
        ramps[0]["start_s"] = 70.0
    if fault == "end":
        ramps[1]["stop_s"] = 89.0
    if fault == "bad_ratio":
        row["link"]["turnaround_ratio"] = 0.0
    if fault == "delay":
        row["link"]["uplink_delay"] = {}
    if fault == "ambiguous":
        row["epoch_event"] = "transmit"
    if fault == "sign":
        row["signal"]["sign"] = "unknown"
    if fault == "units":
        row["units"] = ["km/s"]
    if fault == "path":
        row["participants"] = ["other", "target", "R"]
    with pytest.raises(ValueError):
        predict_radio(row, lambda t: np.array([7000.0, 0.0, 0.0]))


def test_tdm_counts_seals_and_unsupported_reductions(tmp_path):
    path = tmp_path / "radio.tdm"
    rx = site("R", 0.0)
    row = observation(90.0, rx, rx, count=True)
    text = """CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2022-01-02T00:00:00
ORIGINATOR = example
META_START
TIME_SYSTEM = UTC
MODE = SEQUENTIAL
TIMETAG_REF = RECEIVE
PATH = 1,2,1
PARTICIPANT_1 = R
PARTICIPANT_2 = target
CORRECTIONS_APPLIED = NO
DATA_QUALITY = RAW
DOPPLER_COUNT_SCALE = -2
DOPPLER_COUNT_BIAS = 120
DOPPLER_COUNT_ROLLOVER = NO
META_STOP
DATA_START
DOPPLER_COUNT = 2022-01-01T00:00:00 1000
DOPPLER_COUNT = 2022-01-01T00:00:20 3410
DATA_STOP
"""
    args = dict(epoch_utc="2022-01-01T00:00:00", target="target", link=row["link"], sigma=0.01, segment_index=0)

    def decode():
        return radio_tdm_rows(path, **args, signal=row["signal"], reference_frequency_hz=row["reference_frequency_hz"])

    path.write_text(text)
    rows, receipt = decode()
    verify_sources([receipt])
    (obs,) = rows
    verify_observation(obs)
    assert obs["observed"] == -0.25 and obs["integration_interval_s"] == 20.0 and obs["source_indices"] == [0, 1]
    # The time owner accepts both CCSDS calendar and ordinal labels.
    path.write_text(text.replace("2022-01-01", "2022-001"))
    args["epoch_utc"] = "2022-001T00:00:00"
    (ordinal,), _ = decode()
    assert ordinal["epoch_utc"] == "2022-001T00:00:20"
    assert ordinal["observed"] == obs["observed"]
    assert ordinal["integration_interval_s"] == ordinal["time_s"] == 20.0
    verify_observation(ordinal)
    args["epoch_utc"] = "2022-01-01T00:00:00"
    obs["integration_interval_s"] = 19.0
    with pytest.raises(ValueError, match="digest"):
        verify_observation(obs)
    for changed in (
        text.replace("ROLLOVER = NO", "ROLLOVER = YES"),
        text.replace("3410", "500"),
        text.replace("3410", "3410.1"),
        text.replace("3410", "4503599627370496.5"),  # rounds to an integer in binary64
        text.replace("APPLIED = NO", "APPLIED = YES"),
        text.replace("DOPPLER_COUNT =", "DOPPLER_INTEGRATED ="),
    ):
        path.write_text(changed)
        with pytest.raises(ValueError):
            decode()
    with pytest.raises(ValueError):
        verify_sources([receipt])
    path.write_text(
        text[: text.index("DOPPLER_COUNT_SCALE")]
        + "RANGE_MODE = COHERENT\nRANGE_UNITS = km\n"
        + text[text.index("META_STOP") :].replace("DOPPLER_COUNT", "RANGE")
    )
    ranges, _ = radio_tdm_rows(path, **args, path_scale=0.5)
    assert [v["observed"] for v in ranges] == [1000.0, 3410.0]


def test_one_way_clock_recovery():
    report = fit_tracking_batch(demo["radio_problem"](True))
    assert report["success"] and report["observability"]["data_rank"] == 7
    assert abs(report["values"][6] - demo["CLOCK"]) < 3 * np.sqrt(report["data_covariance"][6][6])
    assert abs(report["values"][6] - demo["CLOCK"]) < 1e-10


def test_coherent_fit_event_and_future_isolation(tmp_path):
    problem = demo["radio_problem"]()
    fit = fit_tracking_batch(problem)
    assert fit["success"] and fit["observability"]["data_rank"] == 6
    control = demo["instantaneous_control"](problem, fit)
    assert abs(control["instantaneous_error_hz"]) > 1000 and abs(control["count_error_hz"]) < 0.001
    assert any(r["events"]["dynamics_events"] for g in fit["measurement_evidence"]["fit"] for r in g["records"])
    altered = copy.deepcopy(problem)
    altered["measurements"][-1]["observed"] += 500.0
    changed = fit_tracking_batch(altered)
    assert fit["values"] == changed["values"] and fit["covariance"] == changed["covariance"]
    assert fit["measurement_evidence"]["fit"] == changed["measurement_evidence"]["fit"]
    assert (
        fit["measurement_evidence"]["holdout"][-1]["predicted"]
        == changed["measurement_evidence"]["holdout"][-1]["predicted"]
    )
    seq = run_continuous_tracking_od(problem, tmp_path / "run")
    assert seq["accepted_count"] == 9 and len(seq["holdout"]) == 3
    assert replay_continuous_tracking_od(tmp_path / "run", tmp_path / "replay")["status"] == "replay_verified"
    next(r for r in altered["measurements"] if r["time_s"] == 270 and r["observable"] == "doppler")[
        "integration_interval_s"
    ] = 31.0
    with pytest.raises(ValueError, match="straddles"):
        validate_problem(altered)


def test_native_one_way_tdm_to_fit(tmp_path):
    p = demo["radio_problem"](True)
    native = p["measurements"]
    p["measurements"] = []
    for site_id in "ABC":
        records = [r for r in native if r["station_id"] == site_id]
        path = tmp_path / (site_id + ".tdm")
        header = f"""CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2022-01-02T00:00:00
ORIGINATOR = example
META_START
TIME_SYSTEM = UTC
MODE = SEQUENTIAL
TIMETAG_REF = RECEIVE
PATH = 1,2
PARTICIPANT_1 = target
PARTICIPANT_2 = {site_id}
CORRECTIONS_APPLIED = NO
DATA_QUALITY = RAW
RANGE_MODE = CONSTANT
RANGE_UNITS = km
META_STOP
DATA_START
"""
        lines = [
            f"RANGE = 2022-01-01T00:{int(r['time_s'] // 60):02}:{int(r['time_s'] % 60):02} {r['observed']}"
            for r in records
        ]
        path.write_text(header + "\n".join(lines) + "\nDATA_STOP\n")
        rows, receipt = radio_tdm_rows(
            path,
            segment_index=0,
            epoch_utc="2022-01-01T00:00:00",
            target="target",
            link=records[0]["link"],
            sigma=0.003,
            path_scale=1.0,
        )
        p["measurements"].extend(rows)
        p.setdefault("sources", []).append(receipt)
    result = fit_tracking_batch(p)
    assert result["success"] and abs(result["values"][-1] - demo["CLOCK"]) < 1e-10
    assert all(abs(v) < 1.0e-7 for e in result["measurement_evidence"]["holdout"] for v in e["innovation"])


def test_known_impulse_has_post_event_state_and_reversible_velocity():
    p = demo["radio_problem"]()
    rows, groups, d, model, _ = validate_problem(p)
    x = np.asarray(p["initial_state"])
    before = d.propagate_mean(x, 0.0, 135.0)
    at = d.propagate_mean(before, 135.0, 1.0)
    no_burn = copy.deepcopy(p)
    no_burn["events"] = []
    coast = validate_problem(no_burn)[2].propagate_mean(before, 135.0, 1.0)
    np.testing.assert_allclose(at - coast, [0.0, 0.0, 0.0, 0.0, 0.001, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(d.at_offset(at, 136.0, -1.0), before, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(d.predict(before, 135.0, 1.0)[0], at, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(d.at_offset(at, 136.0, 0.0), at)
    bad = copy.deepcopy(rows[0])
    bad["link"]["receiver"]["position_km"] = (-np.array(bad["link"]["receiver"]["position_km"])).tolist()
    bad["link"]["uplink"] = bad["link"]["receiver"]
    bad["participants"] = ["A", "target", "A"]
    assert "horizon" in model.inspect(bad, x)["rejection_reason"]


def test_doppler_clock_boundary_only_applies_to_matching_signal():
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.dynamics.orbit.propagator import OrbitPropagator
    from sim.estimation.augmented_dynamics import AugmentedONPDynamics, AugmentedParameter
    from sim.estimation.tracking_measurements import TrackingMeasurementModel

    dynamics = AugmentedONPDynamics(
        propagator=OrbitPropagator(numeric_backend="python"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        maneuver_control={"schema": "oel.tracking_maneuvers.v1", "commands": []},
        parameters=[AugmentedParameter(
            "clock", "clock_offset", "s", 1e-8, station_id="R", signal_id="X", active_from_s=20.0
        )],
    )
    model = TrackingMeasurementModel(dynamics, target="target")
    receiver = site("R", 0.0)
    count = observation(30.0, receiver, receiver, count=True)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.0])
    with pytest.raises(ValueError, match="clock arc boundary"):
        model.simulate(dict(count, signal_id="X"), state)
    assert np.isfinite(model.simulate(dict(count, signal_id="S"), state)).all()

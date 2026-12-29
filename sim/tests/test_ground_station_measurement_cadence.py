"""Ground measurement cadence is elapsed time since the last emitted sample."""

from fractions import Fraction
from math import nextafter

import numpy as np
import pytest

from sim.config import GroundStationSection
from sim.ground_stations import evaluate_ground_station_measurements
from sim.sensors.access import _cadence_due


@pytest.mark.parametrize("stream", [False, True], ids=["history", "one-row-at-a-time"])
@pytest.mark.parametrize(("start_s", "hz"), [(0, 10), (86400, 10), (30 * 86400, 10), (86400, 1000)])
def test_fractional_ground_measurements_preserve_due_ticks_and_reject_early_rows(start_s, hz, stream):
    # Build the reference schedule with exact rational times, then round each
    # timestamp once to the float accepted by the engine. Include an early
    # sample before each due time, well outside a few ulps at each epoch.
    due = [start_s + Fraction(tick, hz) for tick in range(101)]
    lead = Fraction(1, 10**6) if start_s else Fraction(1, 10**13)
    times = np.array(sorted(due + [t - lead for t in due[1:]]), dtype=float)
    # A fixed target above the pole stays in view for all these samples.
    station = GroundStationSection(
        id="pole", lat_deg=90.0, lon_deg=0.0, measurements={"enabled": True, "update_cadence_s": 1 / hz}
    )
    state = np.array([500.0, 0.0, 7000.0, 0.0, 0.0, 0.0])
    emitted = []
    skipped = 0
    streams = {} if stream else None
    for chunk in np.split(times, len(times) if stream else 1):
        result = evaluate_ground_station_measurements(
            ground_stations=[station],
            t_s=chunk,
            truth_hist={"sat": np.tile(state, (len(chunk), 1))},
            stream_state=streams,
        )["pole"]["targets"]["sat"]
        emitted.extend(row["time_s"] for row in result["measurements"])
        skipped += result["skipped"]["cadence"]

    assert emitted == [float(t) for t in due]
    assert skipped == len(times) - len(due)


@pytest.mark.parametrize(("start_s", "hz"), [(30 * 86400, 10), (86400, 1000)])
def test_shared_cadence_handles_independently_rounded_endpoints(start_s, hz):
    ticks = [float(start_s + Fraction(i, hz)) for i in range(101)]
    for previous, current in zip(ticks, ticks[1:]):
        assert _cadence_due(current, previous, 1 / hz)
        assert not _cadence_due(current - 1e-6, previous, 1 / hz)
        assert not _cadence_due(previous, previous, 1 / hz)


def test_shared_cadence_rejects_full_clock_step_early_at_exact_binary_boundary():
    previous = 30 * 86400.0
    interval = 0.125
    due = previous + interval
    assert _cadence_due(due, previous, interval)
    assert not _cadence_due(nextafter(due, previous), previous, interval)


@pytest.mark.parametrize("start", [-0.0625, 0.0, 30 * 86400.0])
def test_dense_history_matches_stream_with_invalid_and_occluded_samples(start):
    # Exercise exact cadence boundaries, the ulp just before each, and
    # invalid rows both within a skipped interval and at the due instant.
    times = start + np.arange(385) / 1024
    times = np.sort(np.r_[times, np.nextafter(times[128::128], -np.inf)])
    states = np.tile([500.0, 0.0, 7000.0, 0.0, 0.0, 0.0], (len(times), 1))
    states[[9, 75, 128, 129, 241], 4] = np.nan
    states[130:133, 2] = -7000.0
    station = GroundStationSection(
        id="pole", lat_deg=90.0, lon_deg=0.0,
        measurements={"enabled": True, "update_cadence_s": 0.125, "range_sigma_km": 0.1, "seed": 42},
    )

    def measure(selection, stream):
        result = evaluate_ground_station_measurements(
            ground_stations=[station], t_s=times[selection],
            truth_hist={"sat": states[selection]}, stream_state=stream,
        )
        return result["pole"]["targets"]["sat"]

    batched, streamed = {}, {}
    result = measure(slice(None), batched)
    rows = [measure(slice(i, i + 1), streamed) for i in range(len(times))]
    assert result["measurements"] == [m for row in rows for m in row["measurements"]]
    assert result["skipped"] == {key: sum(row["skipped"][key] for row in rows) for key in result["skipped"]}
    assert result["skipped"]["invalid_state"] == 5
    assert result["skipped"]["line_of_sight"] == 3
    key = ("pole", "sat")
    assert batched[key][0] == streamed[key][0]
    assert batched[key][1].bit_generator.state == streamed[key][1].bit_generator.state


def test_station_stream_reuses_generator_and_preserves_draws(monkeypatch):
    station = GroundStationSection(
        id="station:polar", lat_deg=90.0, lon_deg=0.0,
        measurements={"enabled": True, "seed": 13, "range_sigma_km": 0.01},
    )
    state = np.array([[500.0, 0.0, 7000.0, -0.0, 7.5, 0.0]])
    reference = {}
    batch = evaluate_ground_station_measurements(
        ground_stations=[station], truth_hist={"sat": np.repeat(state, 3, axis=0)},
        t_s=np.array([0.0, 0.5, 1.0]), stream_state=reference,
    )
    original = np.random.default_rng
    created = []

    def record(seed):
        generator = original(seed)
        created.append(generator)
        return generator

    monkeypatch.setattr(np.random, "default_rng", record)
    streams = {}
    rows = []
    for t in [0.0, 0.5, 1.0]:
        result = evaluate_ground_station_measurements(
            ground_stations=[station], truth_hist={"sat": state}, t_s=np.array([t]), stream_state=streams,
        )
        rows.extend(result[station.id]["targets"]["sat"]["measurements"])
    key = (station.id, "sat")
    assert rows == batch[station.id]["targets"]["sat"]["measurements"]
    assert len(created) == 1 and streams[key][1] is created[0]
    assert streams[key][1].bit_generator.state == reference[key][1].bit_generator.state

    bad_id = chr(0xD800)
    with pytest.raises(UnicodeEncodeError):
        evaluate_ground_station_measurements(
            ground_stations=[station], truth_hist={bad_id: state}, t_s=np.array([2.0]),
            stream_state={(station.id, bad_id): streams[key]},
        )


def test_station_frame_selection_preserves_default_and_custom_mapping_behavior():
    from sim.ground_stations import evaluate_ground_station_access

    station = GroundStationSection(id="pole", lat_deg=90.0, lon_deg=0.0, measurements={"enabled": True})
    state = np.array([[500.0, 0.0, 7000.0, 0.0, 7.5, 0.0]])
    histories = {"other": np.zeros((1, 1)), "lower": state, "empty": state, "default": state}
    frames = {"other": "cr3bp_rotating", "lower": "ECI", "empty": ""}

    class CustomFrames(dict):
        def get(self, *args):
            raise AssertionError("custom mappings must be normalized before lookup")

    for catalog in (frames, CustomFrames(frames)):
        inputs = dict(
            ground_stations=[station], t_s=np.array([0.0]), truth_hist=histories, object_state_frames=catalog,
        )
        access, summary = evaluate_ground_station_access(**inputs)
        measured = evaluate_ground_station_measurements(**inputs)
        for targets in (access["pole"]["targets"], summary["pole"], measured["pole"]["targets"]):
            assert list(targets) == ["default", "empty", "lower"]

"""SP3 product flags and interpolation support in direct and mixed GNSS input."""

from dataclasses import replace

import numpy as np
import pytest

from sim.data_io.contracts import Trajectory
from sim.data_io.precise import encode_sp3, read_sp3
from sim.data_io.time import parse_time
from sim.estimation.gnss_products import ORIGIN, Precise, ProductGap
from sim.estimation.mixed_gnss import _product, precise_input


@pytest.fixture
def orbit():
    # Ten samples let a single flag enter or leave the nine-node support.
    t = np.arange(10) * 300
    return Trajectory(
        "G01",
        "EARTH",
        "ITRF",
        parse_time("2020-01-05T00:00:00", "GPS"),
        t,
        np.column_stack((26000 - t / 10, t, 100 + t, np.tile([-0.1, 1, 1], (len(t), 1)))),
        metadata={
            "sp3_header": " " * 46 + "IGSR3",
            "sp3_time_system": "GPS",
            "sp3_flags": [""] * len(t),
            "sp3_clock_records": [{"clock_microseconds": 2.0}] * len(t),
        },
    )


def _precise(orbit, clocks=None):
    return Precise([orbit], receipt="control", realization="IGSR3", relativity_in_clock=True, clocks=clocks)


@pytest.mark.parametrize("column, mark", [(75, "E"), (76, "P"), (79, "M"), (80, "P")])
def test_sp3_flag_follows_nine_sample_support_through_replay(tmp_path, orbit, column, mark):
    # Hilla, SP3-c/d P records, https://files.igs.org/pub/data/format/sp3c.txt
    orbit.metadata["sp3_flags"][0] = " " * (column - 61) + mark
    path = tmp_path / "flag.sp3"
    path.write_bytes(encode_sp3(orbit, satellite_id="G01", coordinate_system="IGSR3"))
    product = _precise(read_sp3(path, frame="ITRF"))
    replay = _product(precise_input(product))
    t = orbit.epoch.tai_seconds - ORIGIN
    for source in (product, replay):
        with pytest.raises(ProductGap):
            source.state("G01", t + 1200)
        assert source.state("G01", t + 1500).clock_s == 2e-6


@pytest.mark.parametrize("flags", ["M", " " * 14 + "m", " " * 17 + "M", " " * 20 + "P"])
def test_sp3_invalid_or_shifted_flags_cannot_bypass_gnss_rejection(orbit, flags):
    spec = precise_input(_precise(orbit))
    spec["records"]["G01"]["flags"][4] = flags
    with pytest.raises(ValueError, match="SP3"):
        _product(spec)


def test_sp3_replay_edits_leave_cached_and_uncached_support_unchanged(orbit):
    product = _precise(orbit)
    t = orbit.epoch.tai_seconds - ORIGIN
    product.state("G01", t + 1200)  # Cache the window centered on sample 4.
    spec = precise_input(product)
    spec["records"]["G01"]["flags"][4] = " " * 14 + "E"
    replay = _product(spec)
    for tag in (t + 1200, t + 1500):
        assert product.state("G01", tag).clock_s == 2e-6
        with pytest.raises(ProductGap, match="SP3 event"):
            replay.state("G01", tag)
    assert precise_input(product)["records"]["G01"]["flags"][4] == ""


def test_sp3_external_clock_samples_are_owned_by_product(orbit):
    tag = orbit.epoch.tai_seconds - ORIGIN + 1200
    clocks = np.array([(tag - 30, 2e-6), (tag, 2e-6), (tag + 30, 2e-6)])
    product = _precise(orbit, clocks={"G01": clocks})
    original = precise_input(product)
    clocks[1, 1] = 3e-6
    assert product.state("G01", tag).clock_s == 2e-6
    clocks[:, 0] += 300.0
    assert product.state("G01", tag).clock_s == 2e-6
    assert precise_input(product) == original


def test_sp3_replay_zero_position_is_not_an_interpolation_node(orbit):
    spec = precise_input(_precise(orbit))
    spec["records"]["G01"]["positions_km"][4] = [0, 0, 0]
    with pytest.raises(ValueError, match="SP3"):
        _product(spec).state("G01", orbit.epoch.tai_seconds - ORIGIN + 1200)


def test_sp3_declared_break_requires_maneuver_marker(orbit):
    metadata = {**orbit.metadata, "discontinuity_sample_indices": [4]}
    with pytest.raises(ValueError, match="discontinuity"):
        _precise(replace(orbit, metadata=metadata))


def test_sp3_clock_bracket_preserves_sub_ulp_light_time(orbit):
    tag = orbit.epoch.tai_seconds - ORIGIN + 1200
    # The rounded absolute GPS second lies exactly at a clock node.
    # Keep the signed emission offset when deciding which neighbors are available.
    assert tag - 1e-8 == tag
    past = _precise(orbit, clocks={"G01": [(tag - 30, 2e-6), (tag, 2e-6)]})
    future = _precise(orbit, clocks={"G01": [(tag, 2e-6), (tag + 30, 2e-6)]})
    with pytest.raises(ProductGap):
        future.state("G01", tag, -1e-8)
    assert past.state("G01", tag, -1e-8).clock_s == 2e-6


def test_sp3_nearest_window_preserves_sub_ulp_light_time(orbit):
    orbit.metadata["sp3_flags"][9] = " " * 19 + "P"
    product = _precise(orbit)
    middle = orbit.epoch.tai_seconds - ORIGIN + 1350
    assert product.state("G01", middle, -1e-8).clock_s == 2e-6
    with pytest.raises(ProductGap):
        product.state("G01", middle, 1e-8)


def _multi_sp3_lines(orbit):
    lines = encode_sp3(orbit, satellite_id="G01", coordinate_system="IGSR3").decode().splitlines()
    lines[2] = "+    3   G01E01R01" + "  0" * 14
    result = []
    for line in lines:
        if line.startswith("PG01"):
            # A corrupt, unselected object must remain outside this import.
            result.extend(["PR01", line, "PE01" + f"{12345.0:14.6f}" + line[18:]])
        else:
            result.append(line)
    return result


def test_receipt_sp3_reads_selected_tracks_once(tmp_path, orbit, monkeypatch):
    from sim.data_io import precise
    from sim.receipts.od_sequential import _gnss_product

    path = tmp_path / "multi.sp3"
    path.write_text("\n".join(_multi_sp3_lines(orbit)) + "\n")
    # G01 has measured velocities, E01 requires derivation.
    expected = [read_sp3(path, object_id=sv, frame="ITRF", derive_velocity=True) for sv in ("E01", "G01")]
    actual = precise._read_sp3_tracks(path, ["E01", "G01"], frame="ITRF", derive_velocity=True)
    for got, want in zip(actual, expected, strict=True):
        assert got.object_id == want.object_id and got.epoch == want.epoch and got.metadata == want.metadata
        assert got.times_s.tobytes() == want.times_s.tobytes()
        assert got.states.tobytes() == want.states.tobytes()

    reads = []
    reader = precise.read_text

    def record_read(source):
        reads.append(source)
        return reader(source)

    monkeypatch.setattr(precise, "read_text", record_read)
    rows = [{"signals": [{"sv": sv} for sv in ("G01", "E01", "G01")]}]
    product = _gnss_product(rows, {"product_mode": "precise"}, {"sp3": path})
    assert reads == [path]
    assert list(product.records) == ["E01", "G01"]
    for track in expected:
        assert product.records[track.object_id][1].tobytes() == (track.states[:, :3] * 1000).tobytes()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "orphan", "earlier", "late_header", "correlation"])
def test_sp3_track_errors_match_individual_selection(tmp_path, orbit, problem):
    from sim.data_io.precise import _read_sp3_tracks

    path = tmp_path / "invalid.sp3"
    lines = _multi_sp3_lines(orbit)
    i = next(i for i, line in enumerate(lines) if line.startswith("PG01"))
    if problem == "missing":
        del lines[i : i + 3 : 2]  # G01 position and velocity at the first epoch.
    elif problem == "duplicate":
        lines.insert(i, lines[i])
    elif problem == "orphan":
        lines.insert(2, lines[i])
    elif problem == "earlier":
        lines[i] = "PG01"
        lines[i + 1] = "PE01" + " " * 56
    elif problem == "late_header":
        lines.insert(i, "%c")
    else:
        lines.insert(i, "EP")
    path.write_text("\n".join(lines) + "\n")
    selected = ["E01", "G01"]
    with pytest.raises(ValueError) as individual:
        for sv in selected:
            read_sp3(path, object_id=sv, frame="ITRF", derive_velocity=True)
    with pytest.raises(type(individual.value)) as grouped:
        _read_sp3_tracks(path, selected, frame="ITRF", derive_velocity=True)
    assert str(grouped.value) == str(individual.value)


@pytest.mark.parametrize("included", [True, False])
def test_sp3_joint_evaluation_matches_separate_polynomials_bitwise(orbit, included):
    from sim.estimation.gnss_products import C

    states = orbit.states.copy()
    # Nonlinear support with a zero axis exercises all terms and signed zeros.
    states[:, 0] += np.arange(len(states)) ** 3 / 32.0
    states[:, 1] += np.array([0.1, 0.2, 0.5, 0.0, -0.1, 0.25, 1.0, -2.0, 0.1, 0.5])
    states[:, 2] = -0.0
    product = Precise(
        [replace(orbit, states=states)], receipt="control", realization="IGSR3", relativity_in_clock=included
    )
    times, positions, _, clocks, _ = product.records["G01"]
    for j in (4, 5):
        coefficients = np.linalg.solve(np.vander(np.arange(-4, 5), increasing=True), positions[j - 4 : j + 5])
        derivative = coefficients[1:] * np.arange(1, 9)[:, None]
        for offset in (-149.99, -0.075, -1e-8, -0.0, 0.0, 1e-8, 0.075, 150.0):
            dt = (times[j] - times[j] + offset) / product.step
            expected = np.polynomial.polynomial.polyval(dt, coefficients)
            velocity = np.polynomial.polynomial.polyval(dt, derivative) / product.step
            rel = 0.0 if included else -2 * float(expected @ velocity) / C**2
            tx = product.state("G01", times[j], offset)
            assert tx.position_m.tobytes() == expected.tobytes()
            assert tx.relativity_s.hex() == rel.hex()
            assert tx.clock_s.hex() == float(clocks[j] + rel).hex()
            assert tx.position_m.flags.owndata and tx.position_m.flags.writeable
            tx.position_m[:] = np.nan
            assert product.state("G01", times[j], offset).position_m.tobytes() == expected.tobytes()


@pytest.mark.parametrize("bad_slot", [4, 5])
def test_sp3_cached_window_checks_both_live_clock_samples(orbit, bad_slot):
    product = _precise(orbit)
    tag = orbit.epoch.tai_seconds - ORIGIN + 1200
    product.state("G01", tag)
    product.records["G01"][3][bad_slot] = np.inf
    with pytest.raises(ProductGap, match="Missing clock support"):
        product.state("G01", tag)


def test_sp3_reloaded_support_uses_updated_coefficients(orbit):
    product = _precise(orbit)
    times, positions, *_ = product.records["G01"]
    tag = times[4] + 60.0
    old = product.state("G01", tag)
    positions[4, 0] += 1.0
    product._window.cache_clear()
    new = product.state("G01", tag)
    assert new.position_m[0] != old.position_m[0]
    replay = _product(precise_input(product))
    assert new.position_m.tobytes() == replay.state("G01", tag).position_m.tobytes()


def test_sp3_truncated_clock_vector_preserves_orbit_gap_diagnostic(orbit):
    product = _precise(orbit)
    times, positions, clock_times, clocks, flags = product.records["G01"]
    product.records["G01"] = (times, positions, clock_times, clocks[:3], flags)
    with pytest.raises(ProductGap, match="^Insufficient continuous SP3 support for G01$"):
        product.state("G01", times[2])

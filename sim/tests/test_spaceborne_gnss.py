"""Receiver geometry, product support and dynamic OD controls."""

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.data_io.rinex import RinexDocument, encode_rinex, parse_rinex, read_rinex_clocks
from sim.estimation.gnss_measurements import (
    SignalPair,
    acquire,
    code_block,
    ionosphere_free,
    observations,
    segment_phase,
)
from sim.estimation.gnss_od import recover
from sim.estimation.gnss_products import WEEK, Broadcast, C, ProductGap, gps_seconds

demo = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/spaceborne_gnss.py"))
fixture, rotation = demo["fixture"], demo["rotation"]


@pytest.mark.parametrize("systems", [("G",), ("E",), ("G", "E")])
def test_clock_sign_bias_and_geometry(systems):
    rows, product, orbit, truth = fixture(systems)
    solution = acquire(rows[0], product, systems=systems)
    np.testing.assert_allclose(solution["position_m"], truth[0, :3] * 1000, atol=0.005, rtol=0.0)
    assert solution["rank"] == 3 + len(systems)
    assert solution["clock_m"] == pytest.approx(132 if systems == ("E",) else 120, abs=0.003)
    if len(systems) == 2:
        assert solution["isb_m"] == pytest.approx(12, abs=0.003)
    bad, _ = code_block(rows[0], product, truth[0, :3] * 1000, -120.0, isb=12.0)
    assert all(abs(m["code_m"] - v - 240.0) < 0.004 for m, v, _, _ in bad)
    report = recover(rows, product, orbit, rotation, fit_count=13, systems=systems, mode="phase")
    assert report["accepted_count"] == 7
    assert report["records"][-1]["filtered_state"][7] == pytest.approx(0.05, abs=0.0001)
    np.testing.assert_allclose(report["holdout"][-1]["state"][:6], truth[-1], atol=0.00001, rtol=0.0)
    assert np.linalg.eigvalsh(report["holdout"][-1]["covariance"])[0] > 0


def test_geometry_antenna_and_missing_support():
    rows, product, _, truth = fixture(("G",))
    row = rows[0]
    with pytest.raises(ValueError, match="inter-system"):
        acquire(row, product, systems=("G", "E"))
    pos = truth[0, :3] * 1000

    def value():
        return code_block(row, product, pos, 120.0)[0][0][1]

    original = value()
    row["receiver_offset_m"] = [2.0, 0.0, 0.0]
    assert value() - original == pytest.approx(-2.0, abs=1.0e-7)
    row["signals"][0]["transmitter_offset_m"] = [2.0, 0.0, 0.0]
    assert value() == pytest.approx(original, abs=1.0e-7)
    row["signals"].append(row["signals"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        acquire(row, product)
    row["signals"].pop()
    for sv in list(product.records)[1:]:
        product.records[sv] = product.records["G01"]
    product._window.cache_clear()
    with pytest.raises(ValueError, match="Weak"):
        acquire(row, product)
    with pytest.raises(ProductGap):
        product.state("G01", row["tag"] - 300)
    with pytest.raises(ProductGap):
        product.state("G15", row["tag"])
    product.records["G01"][3][5] = np.nan
    with pytest.raises(ProductGap, match="clock"):
        value()


def test_combination_and_continuity():
    _, w = demo["PAIRS"]["G"].weights("G")
    x, var = ionosphere_free([100.0, 102.0], [[4.0, 1.0], [1.0, 9.0]], w)
    a, b = 77**2 / (77**2 - 60**2), -(60**2) / (77**2 - 60**2)
    assert x == pytest.approx(100 * a + 102 * b)
    assert var == pytest.approx(4 * a * a + 2 * a * b + 9 * b * b)
    with pytest.raises(ValueError):
        SignalPair(("C1W", "C1W"), ("L1C", "L1C"), 1.0, 0.01).weights("G")
    rows, *_ = fixture(("G",))
    for i, row in enumerate(rows):
        row.update(time_s=10 * i, solution={"clock_m": 0.0})
        row["signals"] = row["signals"][:1]
        if i >= 3:
            row["signals"][0]["geometry_free_m"] += C / 1575.42e6
    rows[5]["signals"][0]["phase_m"] = None
    arcs, _, events = segment_phase(rows, max_gap_s=12, slip_m=0.1, clock_jump_m=1e5)
    assert len(arcs) == 3 and [e["reasons"] for e in events] == [["start"], ["cycle_slip"], ["gap"]]
    m = rows[1]["signals"][0]
    assert m["phase_change_m"] == pytest.approx(
        a * m["phase_counts"]["L1C"] * C / 1575.42e6 + b * m["phase_counts"]["L2W"] * C / 1227.60e6, abs=1e-6
    )
    assert "phase_counts" not in rows[6]["signals"][0]


def test_zero_carrier_phase_marks_missing_rinex_observation():
    def header(value, label):
        return f"{value:<60}{label}"

    raw = "\n".join(
        [
            header("     3.04           O                   M", "RINEX VERSION / TYPE"),
            header("G    4 C1W L1C C2W L2W", "SYS / # / OBS TYPES"),
            header(f'{"":48}GPS', "TIME OF FIRST OBS"),
            header("", "END OF HEADER"),
            "> 2020 01 05 00 00  0.0000000  0  1",
            "G01" + "".join(f"{value:14.3f}  " for value in (20_000_000.0, 0.0, 20_000_000.0, 0.0)),
        ]
    ) + "\n"
    document = parse_rinex(raw)
    rows = observations(
        document,
        {"G": SignalPair(("C1W", "C2W"), ("L1C", "L2W"), 1.0, 1.0)},
        receipt="zero-phase-test",
        source_corrections=(),
        receiver_clock_applied=True,
    )
    signal = rows[0]["signals"][0]
    assert signal["phase_m"] is None
    assert signal["phase_exclusion"] == "missing phase pair"


def test_reset_lock_and_holdout_isolation():
    rows, product, orbit, truth = fixture(("G",), clock_step=True, loss=True)

    def run():
        return recover(
            rows,
            product,
            orbit,
            rotation,
            fit_count=13,
            mode="phase",
            prior_eci=truth[0] + [0.2, 0.1, 0.05, 0.0, 0.0, 0.0],
        )

    r = run()
    events = r["events"]
    assert [e["time_s"] for e in events if e.get("reason") == "clock_reset"] == [100.0]
    arcs = [e for e in events if "arc" in e]
    assert len(arcs) == 11
    assert [(e["sv"], e["time_s"]) for e in arcs if "loss_of_lock" in e["reasons"]] == [("G01", 80.0)]
    assert r["records"][4]["smoothing_boundary"]
    assert r["records"][-1]["filtered_state"][6] == pytest.approx(C * 0.001 + 126.0, abs=0.1)
    assert not np.any(r["records"][2]["transition_from_previous"][8])
    for m in rows[-1]["signals"]:
        m["code_m"] += 1.0e5
    q = run()
    assert r["records"] == q["records"] and r["holdout"][-1]["state"] == q["holdout"][-1]["state"]
    assert q["holdout"][-1]["nis"] > r["holdout"][-1]["nis"]
    rows[0]["partition"] = "holdout"
    with pytest.raises(ValueError, match="partition"):
        run()


def navigation(system="G", health=0):
    fields = [0.0] * 28
    fields[7] = 5153.75
    fields[17] = 258
    fields[18] = 0 if system == "G" else 2048  # Only GPS uses the truncated week here.
    fields[21] = health
    fields[22] = 4.0e-9
    fields[24] = WEEK - 60
    record = dict(
        satellite=system + "01", epoch="2019-04-07T00:00:00", clock_coefficients=[1.0e-5, 0.0, 0.0], orbit_fields=fields
    )
    version = "2.11" if system == "G" else "3.04"
    header = (f"{version:>9}".ljust(20) + "N".ljust(40) + "RINEX VERSION / TYPE", " " * 60 + "END OF HEADER")
    doc = RinexDocument("navigation", version, header, {}, (record,))
    return parse_rinex(encode_rinex(doc).decode())


@pytest.mark.parametrize("system", ["G", "E"])
def test_broadcast_health_cutoff_and_rollover(system):
    doc = navigation(system)
    tag = gps_seconds(doc.records[0]["epoch"])

    def lookup(doc, cut=0, dt=0):
        return Broadcast(doc, cutoff_gps_s=tag + cut, receipt="control").state(system + "01", tag, dt)

    tx = lookup(doc)
    np.testing.assert_allclose(tx.position_m, [5153.75**2, 0.0, 0.0])
    assert tx.clock_s == 1.0e-5 and tx.signal_delay_s == 4e-9 and tx.issue_gps_s == tag - 30
    with pytest.raises(ProductGap):
        lookup(doc, cut=-31)
    with pytest.raises(ProductGap):
        lookup(doc, dt=-31)
    with pytest.raises(ProductGap):
        lookup(doc, dt=15000)
    with pytest.raises(ProductGap):
        lookup(navigation(system, 1))
    doc.records[0]["orbit_fields"][18] = 1
    with pytest.raises(ValueError, match="week"):
        lookup(doc)


def test_clock_file(tmp_path):
    file = tmp_path / "input.clk"
    sample = "AS G01 2020 01 05 00 00  0.000000 1 -1.25D-04\n"
    file.write_text(
        "     3.00           C"
        + " " * 39
        + "RINEX VERSION / TYPE\nGPS"
        + " " * 57
        + "TIME SYSTEM ID\n"
        + " " * 60
        + "END OF HEADER\n"
        + sample
    )
    assert read_rinex_clocks(file, time_system="GPS")["G01"][0][1] == -0.000125
    file.write_text(file.read_text() + sample)
    with pytest.raises(ValueError, match="unordered"):
        read_rinex_clocks(file, time_system="GPS")


def test_normalized_gnss_clock_flag_must_be_boolean():
    rows, product, orbit, _ = fixture(("G",))
    for row in rows:
        row["receiver_clock_applied"] = "false"
    with pytest.raises(ValueError, match="receiver_clock_applied"):
        recover(rows, product, orbit, rotation, fit_count=13)


def test_uncorrected_clock_step_moves_receiver_at_physical_reception():
    rows, product, orbit, truth = fixture(("G",), clock_step=True)
    for i, row in enumerate(rows):
        row["receiver_clock_applied"] = False
        row["tag"] += (120.0 + 0.5 * i) / C + (0.001 if i >= 10 else 0.0)
    r = recover(rows, product, orbit, rotation, fit_count=13, mode="phase")
    assert r["accepted_count"] == 7
    np.testing.assert_allclose(
        r["records"][-1]["filtered_state"][:3], truth[12, :3] + 0.001 * truth[12, 3:], atol=1e-5, rtol=0.0
    )


@pytest.mark.parametrize("mode", ["code", "positions"])
def test_dynamic_code_and_position_baseline(mode):
    rows, product, orbit, truth = fixture(("G",))
    r = recover(rows, product, orbit, rotation, fit_count=13, mode=mode)
    assert r["batch"]["epochs"] == 6 and len(r["records"]) == 7
    np.testing.assert_allclose(r["holdout"][-1]["state"][:6], truth[-1], atol=0.00001, rtol=0.0)
    assert r["holdout"][-1]["assimilated"] is False
    assert ("terms" in r["holdout"][-1]) == (mode == "code")
    rows[2]["flag"] = 1
    with pytest.raises(ValueError, match="discontinuity"):
        recover(rows, product, orbit, rotation, fit_count=13, mode=mode)


def test_precise_products_disallow_extrapolation_gap_and_events():
    for reason in ("times", "flags", "clocks"):
        rows, product, _, _ = fixture(("G",))
        t, _, ct, cv, flags = product.records["G01"]
        tag = rows[0]["tag"]
        if reason == "times":
            t[2] += 1.0
        elif reason == "flags":
            flags[1] = " " * 18 + "M"
        else:
            cv[4] = np.nan
        with pytest.raises(ProductGap):
            product.state("G01", tag, -0.075)


def test_broadcast_cannot_look_past_forecast_origin():
    rows, _, orbit, _ = fixture(("G",))
    br = Broadcast(navigation(), cutoff_gps_s=rows[-1]["tag"], receipt="late")
    with pytest.raises(ValueError, match="cutoff"):
        recover(rows, br, orbit, rotation, fit_count=13)


def test_latest_unhealthy_message_cannot_fall_back_to_an_old_one():
    nav = navigation()
    later = copy.deepcopy(navigation(health=1).records[0])
    later["orbit_fields"][24] = 0.0
    tag = gps_seconds(later["epoch"])
    doc = RinexDocument(nav.kind, nav.version, nav.header, {}, (*nav.records, later))
    br = Broadcast(doc, cutoff_gps_s=tag + 31, receipt="control")
    assert br.state("G01", tag, 29.0).issue_gps_s == tag - 30.0
    with pytest.raises(ProductGap, match="Unhealthy"):
        br.state("G01", tag, 31.0)


def test_lunar_path_requires_opt_in_and_solves_at_transmit_time():
    from sim.estimation.gnss_measurements import path
    from sim.estimation.gnss_products import OMEGA, Transmission

    # Pick the receiver to give a known flight time even with rotation
    # and a moving transmitter. A single evaluation at receive time fails.
    tx_at_emission = np.array([26560000.0, 0.0, 0.0])
    tau = 1.3
    clock_offset = -0.003
    a = OMEGA * tau
    rx = tx_at_emission[0] * np.array([np.cos(a), -np.sin(a), 0.0]) + [0.0, C * tau, 0.0]

    class Moving:
        receipt = "moving-test"
        mode = "synthetic"

        def state(self, sv, tag, offset):
            tx = tx_at_emission + np.array([0, 2500, 0]) * (offset + tau - clock_offset)
            return Transmission(tx, 1e-6, 0.0, None)

    args = Moving(), "G01", 1.42e9, rx
    with pytest.raises(ValueError, match="path length"):
        path(*args)
    with pytest.raises(ValueError, match="boolean"):
        path(*args, cislunar="false")
    with pytest.raises(ValueError, match="path length"):
        path(*args[:3], 2 * rx, cislunar=True)
    value, los, ledger = path(*args, receive_offset_s=clock_offset, cislunar=True)
    assert ledger["flight_time_s"] == pytest.approx(tau, abs=1e-13)
    assert ledger["transmit_offset_s"] == pytest.approx(clock_offset - tau, abs=1e-13)
    np.testing.assert_allclose(los, [0, 1, 0], atol=1e-14)
    assert value == pytest.approx(C * (tau - 1e-6), abs=1e-6)
    assert abs(ledger["earth_rotation_m"]) > 2000
    rows, *_ = fixture(("G",))
    rows[0].update(cislunar=True)
    block, _ = code_block(rows[0], Moving(), rx, -C * clock_offset)
    assert all(row[-1]["cislunar"] and row[-1]["flight_time_s"] > 1 for row in block)


def test_gps_l1_l5_code_pair_and_clock_datum():
    pair = SignalPair(("C1C", "C5Q"), ("L1C", "L5Q"), 1, 0.01, code_bias_m=(0.0, 2.0))
    frequencies, w = pair.weights("G")
    np.testing.assert_array_equal(frequencies, [1575.42e6, 1176.45e6])
    observed = 380e6 + 20 * (frequencies[0] / frequencies) ** 2 + pair.code_bias_m
    code, var = ionosphere_free(observed - pair.code_bias_m, np.eye(2), w)
    assert code == pytest.approx(380e6, abs=1e-6)
    assert var == pytest.approx(w @ w)
    with pytest.raises(ValueError, match="require L1"):
        SignalPair(("C2C", "C5I"), ("L2C", "L5I"), 1, 0.01).weights("G")
    with pytest.raises(ValueError, match="Unsupported"):
        SignalPair(("C1C", "C5W"), ("L1C", "L5W"), 1, 0.01).weights("G")
